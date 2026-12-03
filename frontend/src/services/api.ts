import type {
  BatchResponse,
  CompareResponse,
  DatasetSample,
  DatasetStats,
  EvaluationSummary,
  PredictionResult,
  ProjectOverview,
  RegisteredModel,
} from '../types';

const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';
const RAW_CHARTS_BASE = (import.meta.env.VITE_CHARTS_BASE_URL as string | undefined) || '';

export const API_BASE_URL = RAW_API_BASE.trim().replace(/\/+$/, '');
export const CHARTS_BASE_URL = RAW_CHARTS_BASE.trim().replace(/\/+$/, '');

export function apiUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE_URL}${normalized}`;
}

export function chartUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${CHARTS_BASE_URL}${normalized}`;
}

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(url), init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error((data as { detail?: string; error?: string }).detail || (data as { error?: string }).error || `Request failed (${res.status})`);
  }
  return data as T;
}

export const api = {
  getHealth: () => apiJson<{ status: string; final_model_ready?: boolean }>('/api/health'),
  getProject: () => apiJson<ProjectOverview>('/api/project'),
  getModels: () => apiJson<{ models: RegisteredModel[] }>('/api/models'),
  getEvaluation: () => apiJson<EvaluationSummary>('/api/evaluation'),
  getDatasetStats: () => apiJson<DatasetStats>('/api/dataset/stats'),
  getDatasetSamples: (params: { language?: string; label?: string; split?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params.language) qs.set('language', params.language);
    if (params.label) qs.set('label', params.label);
    if (params.split) qs.set('split', params.split);
    if (params.limit) qs.set('limit', String(params.limit));
    return apiJson<{ count: number; samples: DatasetSample[] }>(`/api/dataset/samples?${qs.toString()}`);
  },
  predict: (text: string, language: string, model_key: string) =>
    apiJson<PredictionResult>('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, language, model_key }),
    }),
  compare: (text: string, language: string, model_keys?: string[]) =>
    apiJson<CompareResponse>('/api/predict/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, language, model_keys }),
    }),
  predictBatchJson: async (file: File, textColumn: string, modelKeys: string[]): Promise<BatchResponse> => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('text_column', textColumn);
    fd.append('model_keys', modelKeys.join(','));
    fd.append('return_csv', 'false');
    return apiJson<BatchResponse>('/api/predict/batch', { method: 'POST', body: fd });
  },
  downloadBatchCsv: async (file: File, textColumn: string, modelKeys: string[]): Promise<Blob> => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('text_column', textColumn);
    fd.append('model_keys', modelKeys.join(','));
    fd.append('return_csv', 'true');
    const res = await fetch(apiUrl('/api/predict/batch'), { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error((err as { detail?: string }).detail || 'Batch CSV download failed');
    }
    return res.blob();
  },
  triggerTraining: (model_keys: string[], epochs?: number) =>
    apiJson<{ started: boolean; reason?: string; status: Record<string, unknown> }>('/api/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_keys, epochs }),
    }),
  getTrainingStatus: () =>
    apiJson<{
      running: boolean;
      current_model: string | null;
      last_completed: string[];
      last_error: string | null;
    }>('/api/train/status'),
};
