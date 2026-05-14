export interface BenchmarkRecord {
  graphHash: string;
  device: string;
  latencyP50: number;
  measuredAt: number;
  contributorId?: string;
}

export interface AddRecordOptions {
  consent?: boolean;
}

function csvEscape(value: string | number | undefined): string {
  if (value === undefined) return "";
  const text = String(value);
  return text.includes(",") ? `"${text.replaceAll("\"", "\"\"")}"` : text;
}

export class BenchmarkDB {
  private records: BenchmarkRecord[] = [];

  async addRecord(record: BenchmarkRecord, options: AddRecordOptions = {}): Promise<void> {
    if (record.contributorId && !options.consent) {
      throw new Error("Explicit consent is required before contributing benchmark data");
    }

    this.records.push({ ...record });
  }

  async query(graphHash: string, device: string): Promise<BenchmarkRecord[]> {
    return this.records
      .filter((record) => record.graphHash === graphHash && record.device === device)
      .map((record) => ({ ...record }));
  }

  async exportCSV(): Promise<string> {
    const header = "graphHash,device,latencyP50,measuredAt,contributorId";
    const rows = this.records.map((record) =>
      [
        record.graphHash,
        record.device,
        record.latencyP50,
        record.measuredAt,
        record.contributorId,
      ].map(csvEscape).join(",")
    );
    return [header, ...rows].join("\n");
  }
}
