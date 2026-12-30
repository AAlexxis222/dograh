import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";

/** A field's label with, beside it, where its value comes from. */
export function LabelWithBadge({ htmlFor, badge, children }: {
    htmlFor?: string;
    badge: React.ReactNode;
    children: React.ReactNode;
}) {
    return (
        <div className="flex flex-wrap items-center justify-between gap-x-2">
            <Label htmlFor={htmlFor} className="text-xs">{children}</Label>
            {badge}
        </div>
    );
}

/** A labelled switch with, beside it, where its value comes from. */
export function SwitchWithBadge({ id, label, badge, checked, onCheckedChange }: {
    id: string;
    label: string;
    badge: React.ReactNode;
    checked: boolean;
    onCheckedChange: (checked: boolean) => void;
}) {
    return (
        <div className="flex flex-wrap items-center justify-between gap-2">
            <Label htmlFor={id} className="text-sm">{label}</Label>
            <div className="ml-auto flex items-center gap-3">
                {badge}
                <Switch id={id} checked={checked} onCheckedChange={onCheckedChange} />
            </div>
        </div>
    );
}
