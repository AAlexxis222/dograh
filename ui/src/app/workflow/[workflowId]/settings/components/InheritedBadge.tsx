"use client";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { getAtPath, hasPath, leafKey, type LeafPath, type SparseDocument } from "@/lib/workflowConfigurationLeaves";

export interface InheritedBadgeProps {
    path: LeafPath;
    // The two provenance layers of WorkflowConfigurationState, widened to the
    // sparse-document shape both of them satisfy: this component only reads the
    // leaf at `path`, so it needs neither materialised type.
    configuration: { own: SparseDocument; base: SparseDocument };
    /** Leaves of the section with an unsaved revert pending. */
    reverted?: ReadonlySet<string>;
    /** Omitted ⇒ the leaf cannot be inherited ⇒ nothing renders. */
    onRevert?: (path: LeafPath) => void;
    /** Offers, while a revert is pending, to drop it. */
    onKeep?: () => void;
    formatBase?: (value: unknown) => string;
}

// A long inherited value (an organization dictionary, say) would push the revert
// link off the row, so the label carries a readable head of it.
const MAX_BASE_LABEL_LENGTH = 40;

export const formatBaseValue = (value: unknown): string => {
    if (typeof value === "object" && value !== null) return JSON.stringify(value);
    const text = String(value);
    return text.length > MAX_BASE_LABEL_LENGTH ? `${text.slice(0, MAX_BASE_LABEL_LENGTH)}…` : text;
};

/** The badge with the action it offers beside it. */
function BadgeWithAction({ badge, onClick, children }: { badge: React.ReactNode; onClick: () => void; children: React.ReactNode }) {
    return (
        <span className="flex flex-wrap items-center gap-x-2">
            {badge}
            <Button
                type="button"
                variant="link"
                size="sm"
                className="h-auto shrink p-0 text-left text-xs font-normal whitespace-normal"
                onClick={onClick}
            >
                {children}
            </Button>
        </span>
    );
}

/**
 * Says whether a setting comes from the organization or from this workflow, and
 * offers the way back to the organization value. Provenance is "own has that
 * path" (see workflowConfigurationLeaves), not "equals the base": a workflow may
 * deliberately store the same value the organization has.
 */
export function InheritedBadge({
    path,
    configuration,
    reverted,
    onRevert,
    onKeep,
    formatBase = formatBaseValue,
}: InheritedBadgeProps) {
    if (!onRevert) return null;

    const pending = reverted?.has(leafKey(path)) ?? false;
    if (pending || !hasPath(configuration.own, path)) {
        const badge = (
            <Badge variant="outline" className="font-normal text-muted-foreground">
                {pending ? "Inherited · unsaved" : "Inherited"}
            </Badge>
        );
        if (!pending || !onKeep) return badge;
        return <BadgeWithAction badge={badge} onClick={onKeep}>Keep this workflow&apos;s settings</BadgeWithAction>;
    }

    const base = getAtPath(configuration.base, path);
    const baseLabel = base === undefined ? "" : ` (${formatBase(base)})`;
    return (
        <BadgeWithAction onClick={() => onRevert(path)} badge={
            <Badge
                variant="secondary"
                className="font-normal"
                title={`Set on this workflow; the organization default is ${base === undefined ? "unset" : formatBase(base)}.`}
            >
                Custom
            </Badge>
        }>
            Use organization default{baseLabel}
        </BadgeWithAction>
    );
}
