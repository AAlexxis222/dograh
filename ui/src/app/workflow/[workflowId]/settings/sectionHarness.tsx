import { useMemo, useState } from "react";

import { UnsavedChangesProvider } from "@/context/UnsavedChangesContext";
import { applyConfigurationPatch, type ConfigurationPatch, type SparseDocument } from "@/lib/workflowConfigurationLeaves";
import { resolveWorkflowConfigurations } from "@/types/workflow-configurations";

import { SECTION_IDS, WorkflowSettingsSections } from "./WorkflowSettingsSections";

const isObject = (value: unknown): value is SparseDocument =>
    typeof value === "object" && value !== null && !Array.isArray(value);

/** Two layers as the API merges them (cascade.py): objects by key at any depth, everything else replaced. */
const merge = (base: SparseDocument, own: SparseDocument): SparseDocument => Object.fromEntries(
    [...new Set([...Object.keys(base), ...Object.keys(own)])].map((key) => {
        const [under, over] = [base[key], own[key]];
        if (isObject(under) && isObject(over)) return [key, merge(under, over)];
        return [key, over === undefined ? under : over];
    }),
);

/** For tests: one settings section of a workflow whose saves land and are read back. */
export function SectionHarness({ section, base, initialOwn, save, classifierPrompt = "" }: {
    section: string;
    base: SparseDocument;
    initialOwn: SparseDocument;
    save: (patch: ConfigurationPatch) => Promise<void> | void;
    classifierPrompt?: string;
}) {
    const [own, setOwn] = useState(initialOwn);
    // The same object until something is saved, like the page's.
    const configuration = useMemo(() => resolveWorkflowConfigurations({ effective: merge(base, own), own, base }), [base, own]);
    return <UnsavedChangesProvider><WorkflowSettingsSections
        workflowId={7} workflowName="Clinic bot" hide={SECTION_IDS.filter((id) => id !== section)}
        configurationState={configuration}
        defaultCallDispositions={[{ code: "lead", description: "Lead" }]} defaultAnswerClassifierPrompt={classifierPrompt} textChatInactivityTimeoutConstraints={null} widgetTextDefaults={null}
        templateContextVariables={{}} saveTemplateContextVariables={async () => {}} saveDictionary={async () => {}}
        saveWorkflowConfigurations={async (patch) => { await save(patch); setOwn(applyConfigurationPatch(own, patch)); }}
    /></UnsavedChangesProvider>;
}
