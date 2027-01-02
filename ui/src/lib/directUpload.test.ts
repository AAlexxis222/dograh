import { afterEach, describe, expect, it, vi } from 'vitest';

import { uploadToStorage } from './directUpload';

const file = new File(['name'], 'list.csv', { type: 'text/csv' });
const form = {
    upload_url: 'https://storage.test/bucket/',
    upload_fields: { key: 'campaigns/7/list.csv', 'Content-Type': 'text/csv', policy: 'signed' },
};

describe('uploadToStorage', () => {
    afterEach(() => vi.unstubAllGlobals());

    it('posts every signed field unchanged, with the file last', async () => {
        const post = vi.fn().mockResolvedValue({ ok: true });
        vi.stubGlobal('fetch', post);

        await uploadToStorage(form, file);

        const [url, options] = post.mock.calls[0];
        expect([url, options.method, options.credentials]).toEqual([form.upload_url, 'POST', 'omit']);
        // The browser sets the multipart boundary itself.
        expect(options.headers).toBeUndefined();
        expect(Array.from(options.body.entries())).toEqual([...Object.entries(form.upload_fields), ['file', file]]);
    });

    it('fails when storage refuses the file', async () => {
        vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 400 }));

        await expect(uploadToStorage(form, file)).rejects.toThrow('File upload failed for list.csv (HTTP 400)');
    });
});
