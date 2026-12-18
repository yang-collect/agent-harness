export const defaultDocumentScope = '/api/documents/local/default';

export function documentPreviewUrl({ document_id, generation }) {
  const query = new URLSearchParams({ document_id });
  if (generation) query.set('generation', generation);
  return '/documents?' + query;
}

export const documentStatusLabels = {
  pending: '排队中', processing: '解析中', finalizing: '生成衍生产物',
  completed: '解析完成', failed: '解析失败', cancelled: '已取消',
};

const formatAliases = {
  text: 'txt', markdown: 'md', 'x-markdown': 'md', htm: 'html',
  jpeg: 'jpg', tif: 'tiff', wave: 'wav',
};

export const isDocumentActive = (status) => ['pending', 'processing', 'finalizing'].includes(status);

export function documentFormat(filename) {
  const suffix = filename.includes('.') ? filename.split('.').pop().toLowerCase() : '';
  return Object.hasOwn(formatAliases, suffix) ? formatAliases[suffix] : suffix;
}

export async function documentApi(path, options) {
  const response = await fetch(path, options);
  if (response.ok) return response.json();
  const { detail } = await response.json().catch(() => ({}));
  const message = typeof detail === 'string' ? detail : detail?.message ?? detail?.[0]?.msg;
  throw new Error(message || '请求失败（' + response.status + '）。');
}

export async function uploadDocument(base, file, format, overrides) {
  const query = new URLSearchParams({ title: file.name, format });
  if (overrides) query.set('overrides', JSON.stringify(overrides));
  return documentApi(base + '/upload?' + query, {
    method: 'POST',
    headers: { 'Idempotency-Key': crypto.randomUUID() },
    body: file,
  });
}
