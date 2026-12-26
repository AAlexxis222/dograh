import { useEffect, useState } from 'react';

/** Whether the chat builder is switched on; `undefined` until the server says. */
export function useWorkflowBuilderEnabled(): boolean | undefined {
    const [enabled, setEnabled] = useState<boolean>();
    useEffect(() => {
        fetch('/api/config/builder')
            .then(response => response.json())
            .then(config => setEnabled(config.enabled === true))
            .catch(() => setEnabled(false));
    }, []);
    return enabled;
}
