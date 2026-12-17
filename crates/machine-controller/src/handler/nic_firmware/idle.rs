// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Carry qualified NIC work through an unassigned host's existing DPU maintenance.

use carbide_uuid::machine::HostMachineId;
use db::TransactionVending as _;
use model::machine::nic_firmware::idle::{NicFirmwareIdleUpdate, hardware_wait_reason};
use model::machine::nic_firmware::initial::InitialNicFirmwareStage;
use model::machine::{
    DpuMachine, HostMachine, MachineLastRebootRequestedMode, ManagedHostStateSnapshot,
    ReprovisionRequest,
};
use model::machine_pending_action::MachinePendingActionKind;
use state_controller::CheckApplied as _;
use state_controller::state_handler::StateHandlerError;

use crate::config::MachineStateHandlerSiteConfig;
use crate::context::{MachineStateHandlerServices, MutationRetries};

/// The observed host selects the claim locks. Recheck the locked host before
/// committing a previously unstarted DPU request.
///
/// # Arguments
/// * `host` - Host hardware reported before the DPF start.
/// * `site` - The site opt-in, Scout reporting timeout and qualified platforms.
pub(in crate::handler) fn can_assess_dpf_nics(
    host: &HostMachine,
    site: &MachineStateHandlerSiteConfig,
) -> bool {
    site.firmware_global.nic_firmware_updates_enabled
        && site.machine_state_controller.scout_reporting_timeout > chrono::TimeDelta::zero()
        && db::nic_firmware::initial::current_inventory(host)
            .is_some_and(|(report, _)| !report.devices.is_empty())
        && host
            .status
            .hardware_info
            .as_ref()
            .and_then(|info| info.dmi_data.as_ref())
            .is_some_and(|dmi| {
                site.firmware_global
                    .nic_firmware_platforms
                    .iter()
                    .any(|platform| {
                        platform.sys_vendor == dmi.sys_vendor
                            && platform.product_name == dmi.product_name
                    })
            })
}

/// Reserve a post-reboot NIC check with the DPU start. The caller commits the
/// DPU start timestamps in this transaction before sending a hardware request.
///
/// # Arguments
/// * `txn` - Transaction holding the unassigned Ready host, its DPUs and enabled power policy.
/// * `snapshot` - Current host and DPU requests reloaded under those locks.
/// * `site` - Current enablement and platform qualification for this host.
/// * `power_management_enabled` - Whether the Ready controller applies the host's power policy.
pub(in crate::handler) async fn reserve_after_dpu(
    txn: &mut db::Transaction<'_>,
    snapshot: &ManagedHostStateSnapshot,
    site: &MachineStateHandlerSiteConfig,
    power_management_enabled: bool,
) -> db::DatabaseResult<bool> {
    let host = &snapshot.host_snapshot;
    let firmware = &site.firmware_global;
    if hardware_wait_reason(snapshot, power_management_enabled, site.dpf_enabled).is_some() {
        return Ok(false);
    }
    if db::machine_pending_action::is_outstanding(
        &mut *txn,
        &host.id,
        MachinePendingActionKind::DpuServiceSync,
    )
    .await?
    {
        return Ok(false);
    }
    let baseline = db::nic_firmware::baseline::find(&mut *txn, host.id)
        .await?
        .unwrap_or_default();
    // Release or ingestion can return through Ready to resume a started DPU.
    // Its saved NIC check still owns readiness, even if it owes no cards yet.
    if baseline.initial_preparation.is_some() {
        return Ok(false);
    }
    // The host is already locked. Yield immediately to a catalog writer that
    // may also need this host before deciding which NIC work to reserve.
    db::nic_firmware::initial::lock_catalog_for_read(txn).await?;
    let needs_check = db::nic_firmware::initial::needs_post_dpu_check(
        &mut *txn,
        host,
        &baseline,
        |cards, changes| {
            firmware
                .initial_nic_firmware_options(
                    host,
                    cards.iter().map(|card| &card.resolution.entry.firmware),
                    changes,
                    &site.legacy_supernic_firmware_pairs,
                )
                .is_ok()
        },
    )
    .await?;
    if needs_check {
        db::nic_firmware::baseline::update(txn, host.id, |baseline| {
            baseline.idle_update = Some(NicFirmwareIdleUpdate::Started);
            baseline.initial_preparation = Some(InitialNicFirmwareStage::Requalifying {
                cards: Vec::new(),
                submitted: Vec::new(),
            });
        })
        .await?;
    }
    Ok(needs_check)
}

/// Dispatch each requested physical DPU once and fence the resulting transition.
/// The host has a committed unassigned DPF/NIC reservation. Keep the returned
/// transaction through the state write so a new operator Restart cannot be lost.
///
/// # Arguments
/// * `snapshot` - Unassigned host revision and attached DPU requests to confirm.
/// * `dpus` - Participating DPUs, with each physical device listed once.
/// * `services` - BMC access and database for each acknowledgement and the final fence.
pub(in crate::handler) async fn restart_reserved_dpus(
    snapshot: &ManagedHostStateSnapshot,
    dpus: &[&DpuMachine],
    services: &MachineStateHandlerServices,
) -> Result<db::Transaction<'static>, StateHandlerError> {
    for dpu in dpus {
        if let Some(request) = &dpu.reprovision_requested {
            restart_reserved_dpu(&snapshot.host_snapshot, dpu, request, services)
                .await
                .inspect_err(|error| {
                    tracing::warn!(
                        host_id = %snapshot.host_snapshot.id,
                        dpu_id = %dpu.id,
                        %error,
                        "Failed to complete reserved DPU restart"
                    );
                })?;
        }
    }
    let mut txn = services
        .db_pool
        .txn_begin()
        .await
        .map_err(StateHandlerError::from_transaction)?;
    db::machine::try_confirm_dpu_restarts(
        &mut txn,
        &snapshot.host_snapshot.id,
        snapshot.host_snapshot.state.version,
        &snapshot.dpu_snapshots,
    )
    .await?
    .check_applied()?;
    Ok(txn)
}

/// Skip a restart already accepted for this host and DPU request.
/// Record a new acceptance before sending the next sibling's command.
///
/// # Arguments
/// * `host` - The unassigned host with the committed DPF and NIC reservation.
/// * `dpu` - The attached DPU to restart.
/// * `request` - The captured reprovision generation to acknowledge.
/// * `services` - BMC access and the database used to commit the acceptance.
async fn restart_reserved_dpu(
    host: &HostMachine,
    dpu: &DpuMachine,
    request: &ReprovisionRequest,
    services: &MachineStateHandlerServices,
) -> Result<(), StateHandlerError> {
    if request.restart_accepted_for(host.id) {
        return Ok(());
    }

    // A lost reply can follow an accepted reset. Surface it to the controller
    // before the transport can restart the same boot a second time.
    let access = services.bmc_access_info_for_machine(dpu).await?;
    let bmc = services
        .connect_bmc_at(dpu.id.into(), &access, MutationRetries::None)
        .await?;
    let requested_at = super::super::restart_dpu_power(dpu, &bmc).await?;
    let mut txn = services
        .db_pool
        .txn_begin()
        .await
        .map_err(StateHandlerError::from_transaction)?;
    db::machine::try_record_dpu_reprovision_restart(
        &mut txn,
        &host.id,
        &dpu.id,
        request,
        host.state.version,
    )
    .await?
    .check_applied()?;
    db::machine::update_reboot_requested_explicit_time(
        &dpu.id.into(),
        txn.as_mut(),
        MachineLastRebootRequestedMode::Reboot,
        requested_at,
    )
    .await?;
    txn.commit()
        .await
        .map_err(StateHandlerError::from_transaction)
}

/// Read the durable idle NIC reservation, which survives a DPU request restart.
/// Pass the caller's transaction when the decision shares its locked snapshot.
pub(in crate::handler) async fn has_started_reservation(
    db: impl db::db_read::DbReader<'_>,
    host_id: HostMachineId,
) -> db::DatabaseResult<bool> {
    Ok(db::nic_firmware::baseline::find(db, host_id)
        .await?
        .is_some_and(|baseline| baseline.idle_update == Some(NicFirmwareIdleUpdate::Started)))
}
