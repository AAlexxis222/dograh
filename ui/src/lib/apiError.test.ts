import { expect, it } from "vitest";

import { detailFromError } from "./apiError";

it("shows the hint of a refusal, such as a model catalog write by a member", () => {
    const refusal = {
        detail: {
            code: "model_catalog_forbidden",
            where: "PUT /api/v1/organizations/provider-connections/1",
            reason: "only XPAND operators change an organization's model catalog",
            hint: "ask an XPAND operator to make this change",
        },
    };
    expect(detailFromError(refusal, "Failed to save provider connection")).toBe("ask an XPAND operator to make this change");
});

it("falls back when the detail says nothing readable", () => {
    for (const error of [undefined, null, {}, { detail: null }, { detail: { code: "x" } }, { detail: [] }]) {
        expect(detailFromError(error, "Failed")).toBe("Failed");
    }
});
