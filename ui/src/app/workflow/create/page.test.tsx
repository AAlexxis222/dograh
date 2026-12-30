import { fireEvent, render, screen } from '@testing-library/react';
import type { ReactNode } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

import CreateWorkflowPage from './page';

const mocks = vi.hoisted(() => ({ createBlankWorkflow: vi.fn() }));
vi.mock('@/components/layout/PageShell', () => ({ PageShell: ({ children }: { children: ReactNode }) => <div>{children}</div> }));
vi.mock('@/components/workflow-builder/WorkflowBuilder', () => ({ WorkflowBuilder: () => <div>Chat builder</div> }));
vi.mock('@/components/workflow/useCreateBlankWorkflow', () => ({
    useCreateBlankWorkflow: () => ({ createBlankWorkflow: mocks.createBlankWorkflow, isCreating: false, ready: true }),
}));

const answer = (enabled: boolean) => vi.fn(async () => new Response(JSON.stringify({ enabled })));

beforeEach(() => vi.clearAllMocks());
afterEach(() => vi.unstubAllGlobals());

it('offers a blank agent, and no chat builder, while the builder is off', async () => {
    const fetchConfig = answer(false);
    vi.stubGlobal('fetch', fetchConfig);
    render(<CreateWorkflowPage />);

    fireEvent.click(await screen.findByRole('button', { name: 'Create blank agent' }));

    expect(mocks.createBlankWorkflow).toHaveBeenCalledOnce();
    expect(screen.queryByText('Chat builder')).toBeNull();
    expect(fetchConfig).toHaveBeenCalledWith('/api/config/builder');
});

it('shows the chat builder when it is switched on', async () => {
    vi.stubGlobal('fetch', answer(true));
    render(<CreateWorkflowPage />);

    expect(await screen.findByText('Chat builder')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Create blank agent' })).toBeNull();
});

it('treats a switch it cannot read as off', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new Error('offline'); }));
    render(<CreateWorkflowPage />);

    expect(await screen.findByRole('button', { name: 'Create blank agent' })).toBeTruthy();
    expect(screen.queryByText('Chat builder')).toBeNull();
});
