"use client";

import { PageShell } from '@/components/layout/PageShell';
import { Button } from '@/components/ui/button';
import { useCreateBlankWorkflow } from '@/components/workflow/useCreateBlankWorkflow';
import { useWorkflowBuilderEnabled } from '@/components/workflow-builder/useWorkflowBuilderEnabled';
import { WorkflowBuilder } from '@/components/workflow-builder/WorkflowBuilder';

export default function CreateWorkflowPage() {
    const builderEnabled = useWorkflowBuilderEnabled();
    return <PageShell className="flex min-h-[calc(100vh-80px)] max-w-[1500px] flex-col py-6 md:px-8">
        {builderEnabled === true && <WorkflowBuilder />}
        {builderEnabled === false && <CreateBlankAgent />}
    </PageShell>;
}

// Where a user with no agents lands, so it has to offer one without the builder.
function CreateBlankAgent() {
    const { createBlankWorkflow, isCreating, ready } = useCreateBlankWorkflow();
    return <div className="flex flex-1 flex-col items-center justify-center gap-3 text-center">
        <h1 className="text-xl font-semibold tracking-tight">Create an agent</h1>
        <p className="text-sm text-muted-foreground">Start from scratch with an empty workflow.</p>
        <Button onClick={() => void createBlankWorkflow()} disabled={isCreating || !ready}>
            {isCreating ? 'Creating...' : 'Create blank agent'}
        </Button>
    </div>;
}
