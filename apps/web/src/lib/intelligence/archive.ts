import type { AuditResult } from './engine';
export type AuditEntry = { id: string; at: string; name: string; report: AuditResult };
export const ARCHIVE_KEY = 'vision-studio.audits.v1';
export function loadArchive(storage: Pick<Storage, 'getItem'>): AuditEntry[] {
  try {
    const data = JSON.parse(storage.getItem(ARCHIVE_KEY) ?? '[]');
    if (!Array.isArray(data)) return [];
    return data
      .filter(
        (x): x is AuditEntry =>
          x &&
          typeof x.id === 'string' &&
          typeof x.at === 'string' &&
          typeof x.name === 'string' &&
          x.report?.protocol === 'resnet18-audit-v1' &&
          typeof x.report.target === 'string' &&
          typeof x.report.prediction === 'string' &&
          Number.isInteger(x.report.targetIndex) &&
          Number.isFinite(x.report.baseline) &&
          Number.isFinite(x.report.confidence) &&
          Number.isFinite(x.report.entropy) &&
          typeof x.report.abstain === 'boolean' &&
          Number.isFinite(x.report.dark?.score) &&
          (x.report.region === null ||
            [x.report.region?.high, x.report.region?.low, x.report.region?.coverage].every(
              Number.isFinite,
            )) &&
          Array.isArray(x.report.models) &&
          x.report.models.every(
            (m: { name?: unknown; prediction?: unknown; score?: unknown }) =>
              m &&
              typeof m.name === 'string' &&
              typeof m.prediction === 'string' &&
              Number.isFinite(m.score),
          ),
      )
      .slice(0, 30);
  } catch {
    return [];
  }
}
export function saveArchive(storage: Pick<Storage, 'setItem'>, entries: AuditEntry[]) {
  storage.setItem(ARCHIVE_KEY, JSON.stringify(entries.slice(0, 30)));
}
