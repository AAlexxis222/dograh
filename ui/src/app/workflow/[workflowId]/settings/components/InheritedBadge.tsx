"use client";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
    applyConfigurationPatch,
    type ConfigurationPatch,
    getAtPath,
    hasPath,
    leafKey,
    type LeafPath,
    type SparseDocument,
} from "@/lib/workflowConfigurationLeaves";

export interface InheritedBadgeProps {
    path: LeafPath;
    // The two provenance layers of WorkflowConfigurationState, widened to the
    // sparse-document shape both of them satisfy: this component only reads the
    // leaf at `path`, so it needs neither materialised type.
    configuration: { own: SparseDocument; base: SparseDocument };
    /** What a save of the section would send now. */
    patch: ConfigurationPatch;
    /** Omitted ⇒ the leaf cannot be inherited ⇒ nothing renders. */
    onRevert?: (path: LeafPath) => void;
    /** Drops the pending revert; given only while there is one. */
    onKeep?: () => void;
    /** While the section saves: the save re-seeds it, so a way back pressed then would be lost. */
    disabled?: boolean;
    formatBase?: (value: unknown) => string;
}

// A long inherited value (an organization dictionary, say) would push the revert
// link off the row, so the label carries a readable head of it.
const MAX_BASE_LABEL_LENGTH = 40;

export const formatBaseValue = (value: unknown): string => {
    if (typeof value === "object" && value !== null) return JSON.stringify(value);
    const text = String(value);
    if (text.trim() === "") return "empty";
    return text.length > MAX_BASE_LABEL_LENGTH ? `${text.slice(0, MAX_BASE_LABEL_LENGTH)}…` : text;
};

/** The badge with the action it offers beside it. */
function BadgeWithAction({ badge, onClick, disabled, children }: {
    badge: React.ReactNode;
    onClick: () => void;
    disabled?: boolean;
    children: React.ReactNode;
}) {
    return (
        <span className="flex flex-wrap items-center gap-x-2">
            {badge}
            <Button
                type="button"
                variant="link"
                size="sm"
                className="h-auto shrink p-0 text-left text-xs font-normal whitespace-normal"
                onClick={onClick}
                disabled={disabled}
            >
                {children}
            </Button>
        </span>
    );
}

/** Whether the patch writes the setting at `path` or, when that is a block, one inside it. */
const touches = (patch: ConfigurationPatch, path: LeafPath): boolean =>
    [...patch.set.map((item) => item.path), ...patch.unset]
        .some((edited) => leafKey(edited.slice(0, path.length)) === leafKey(path));

/**
 * Says whether a setting comes, once saved, from the organization or from this
 * workflow, and offers the way back to the organization value. Provenance is "own
 * has that path" (see workflowConfigurationLeaves), not "equals the base": a
 * workflow may deliberately store the same value the organization has.
 */
export function InheritedBadge({
    path,
    configuration,
    patch,
    onRevert,
    onKeep,
    disabled,
    formatBase = formatBaseValue,
}: InheritedBadgeProps) {
    if (!onRevert) return null;

    const unsaved = touches(patch, path) ? " · unsaved" : "";
    if (!hasPath(applyConfigurationPatch(configuration.own, patch), path)) {
        const badge = <Badge variant="outline" className="font-normal text-muted-foreground">Inherited{unsaved}</Badge>;
        if (!onKeep) return badge;
        return <BadgeWithAction badge={badge} onClick={onKeep} disabled={disabled}>Keep this workflow&apos;s settings</BadgeWithAction>;
    }

    const base = getAtPath(configuration.base, path);
    const baseLabel = base === undefined ? "" : ` (${formatBase(base)})`;
    const badge = (
        <Badge
            variant="secondary"
            className="font-normal"
            title={`Set on this workflow; the organization default is ${base === undefined ? "unset" : formatBase(base)}.`}
        >
            Custom{unsaved}
        </Badge>
    );
    // Nothing stored yet ⇒ nothing to go back from.
    if (!hasPath(configuration.own, path)) return badge;
    return <BadgeWithAction badge={badge} onClick={() => onRevert(path)} disabled={disabled}>Use organization default{baseLabel}</BadgeWithAction>;
}
