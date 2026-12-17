-- Record the latest physical Scout capability during a reserved idle NIC check.
-- Its poll time distinguishes that sample from a heartbeat written by older Core.
ALTER TABLE machines ADD COLUMN nic_firmware_scout jsonb;
