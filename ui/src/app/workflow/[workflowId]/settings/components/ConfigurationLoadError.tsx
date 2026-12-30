import { Button } from "@/components/ui/button";
import { Card, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";

/** Stands in for the settings while their layers could not be loaded: editing without them would save over what is stored. */
export function ConfigurationLoadError({ message, onRetry }: { message: string; onRetry: () => Promise<boolean> }) {
    return (
        <Card role="alert">
            <CardHeader>
                <CardTitle className="text-base">Settings unavailable</CardTitle>
                <CardDescription>{message}</CardDescription>
            </CardHeader>
            <CardFooter>
                <Button type="button" variant="outline" onClick={() => { void onRetry(); }}>Retry</Button>
            </CardFooter>
        </Card>
    );
}
