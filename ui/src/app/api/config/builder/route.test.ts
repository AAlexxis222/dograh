import { afterEach, expect, it, vi } from 'vitest';

import { GET } from './route';

afterEach(() => vi.unstubAllEnvs());

it.each([
    [undefined, false],
    ['false', false],
    ['true', true],
    // The API reads the same variable without regard to case.
    ['True', true],
])('reports ENABLE_WORKFLOW_BUILDER=%s as enabled: %s', async (value, enabled) => {
    vi.stubEnv('ENABLE_WORKFLOW_BUILDER', value);
    expect(await (await GET()).json()).toEqual({ enabled });
});
