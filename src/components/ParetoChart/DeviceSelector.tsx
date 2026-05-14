import type { DeviceProfile } from "../../analysis/device-predictor";

interface DeviceSelectorProps {
  devices: DeviceProfile[];
  value: string;
  onChange: (deviceId: string) => void;
}

export function DeviceSelector({ devices, value, onChange }: DeviceSelectorProps) {
  return (
    <label style={{ display: "grid", gap: 4, color: "#9fb6d0", fontSize: 12 }}>
      Target device
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        style={{
          background: "rgba(8,14,26,0.95)",
          border: "1px solid rgba(90,246,255,0.25)",
          borderRadius: 6,
          color: "#d6f6ff",
          padding: "6px 8px",
        }}
      >
        {devices.map((device) => (
          <option key={device.id} value={device.id}>{device.name}</option>
        ))}
      </select>
    </label>
  );
}
