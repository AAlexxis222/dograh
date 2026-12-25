import { render, screen } from '@testing-library/react';
import type { ReactNode } from 'react';
import { expect, it, vi } from 'vitest';

import { CreateWorkflowButton } from './CreateWorkflowButton';

const mocks = vi.hoisted(() => ({ builderEnabled: false }));
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock('@/components/workflow-builder/useWorkflowBuilderEnabled', () => ({ useWorkflowBuilderEnabled: () => mocks.builderEnabled }));
vi.mock('./useCreateBlankWorkflow', () => ({
    useCreateBlankWorkflow: () => ({ createBlankWorkflow: vi.fn(), isCreating: false, ready: true }),
}));
vi.mock('@/components/ui/dropdown-menu', () => ({
    DropdownMenu: ({ children }: { children: ReactNode }) => children,
    DropdownMenuTrigger: ({ children }: { children: ReactNode }) => children,
    DropdownMenuContent: ({ children }: { children: ReactNode }) => children,
    DropdownMenuItem: ({ children }: { children: ReactNode }) => <div>{children}</div>,
}));

it.each([false, true])('offers the agent builder only when it is switched on (%s)', enabled => {
    mocks.builderEnabled = enabled;
    render(<CreateWorkflowButton />);

    expect(screen.queryByText('Use Agent Builder') !== null).toBe(enabled);
    expect(screen.getByText('Blank Canvas')).toBeTruthy();
});
