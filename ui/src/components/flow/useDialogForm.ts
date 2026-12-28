import { type Dispatch, type SetStateAction, useEffect, useRef } from "react";

import { isDeepEqual } from "@/lib/workflowConfigurationLeaves";

/**
 * Seeds the form of a dialog when it opens and keeps it up to date while it
 * stays open: when the data behind it is replaced (a save that answers, a
 * validation, undo), a field the user has not changed takes the new value and
 * one the user has changed keeps theirs. `seed` must change only with the data.
 */
export function useDialogForm<Form extends object>(
    open: boolean,
    seed: () => Form,
    setForm: Dispatch<SetStateAction<Form>>,
) {
    const seeded = useRef<Form | null>(null);
    useEffect(() => {
        const before = seeded.current;
        const next = open ? seed() : null;
        seeded.current = next;
        if (next) setForm((form) => (before ? takeNewValues(form, before, next) : next));
    }, [open, seed, setForm]);
}

function takeNewValues<Form extends object>(form: Form, before: Form, next: Form): Form {
    const fields = Object.keys(next) as Array<keyof Form>;
    const untouched = fields.filter((field) => isDeepEqual(form[field], before[field]));
    return { ...form, ...Object.fromEntries(untouched.map((field) => [field, next[field]])) };
}
