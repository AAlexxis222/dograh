import type { DocumentUploadResponseSchema } from '@/client/types.gen';

type UploadForm = Pick<DocumentUploadResponseSchema, 'upload_url' | 'upload_fields'>;

/** Posts `file` to storage with the signed form the API returned for it. */
export async function uploadToStorage(form: UploadForm, file: File): Promise<void> {
    const body = new FormData();
    for (const [name, value] of Object.entries(form.upload_fields)) {
        body.append(name, value);
    }
    // Storage ignores the form fields that follow the file, so it goes last.
    body.append('file', file);

    const response = await fetch(form.upload_url, { method: 'POST', body, credentials: 'omit' });
    if (!response.ok) {
        throw new Error(`File upload failed for ${file.name} (HTTP ${response.status})`);
    }
}
