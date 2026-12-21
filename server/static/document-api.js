export const defaultDocumentScope = '/api/documents/local/default';

/** 由文档 ID 与可选代次拼接文档预览页的 URL。 */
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

/** 判断文档是否仍处于解析中的活跃状态。 */
export const isDocumentActive = (status) => ['pending', 'processing', 'finalizing'].includes(status);

/** 从文件名提取扩展名，经别名表归一化后作为文档格式标识返回。 */
export function documentFormat(filename) {
  const suffix = filename.includes('.') ? filename.split('.').pop().toLowerCase() : '';
  return Object.hasOwn(formatAliases, suffix) ? formatAliases[suffix] : suffix;
}

/** 文档 API 请求封装：成功返回 JSON，失败时从响应 detail 中提取错误信息并抛出。 */
export async function documentApi(path, options) {
  const response = await fetch(path, options);
  if (response.ok) return response.json();
  const { detail } = await response.json().catch(() => ({}));
  const message = typeof detail === 'string' ? detail : detail?.message ?? detail?.[0]?.msg;
  throw new Error(message || '请求失败（' + response.status + '）。');
}

/** 以文件体 POST 上传文档，携带随机幂等键防止重复提交；overrides 以 JSON 写入查询参数。 */
export async function uploadDocument(base, file, format, overrides) {
  const query = new URLSearchParams({ title: file.name, format });
  if (overrides) query.set('overrides', JSON.stringify(overrides));
  return documentApi(base + '/upload?' + query, {
    method: 'POST',
    headers: { 'Idempotency-Key': crypto.randomUUID() },
    body: file,
  });
}
