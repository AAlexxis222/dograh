import { Loader2, Upload } from "lucide-react";

import { Button } from "@/components/ui/button";

/** Picks a custom ambient audio from disk; `inputRef` lets the form clear the choice once it is uploaded. */
export function AmbientAudioUpload({ inputRef, isUploading, onFile }: {
    inputRef: React.RefObject<HTMLInputElement | null>;
    isUploading: boolean;
    onFile: (file: File) => void;
}) {
    return (
        <div>
            <input
                ref={inputRef}
                type="file"
                accept="audio/*"
                onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) onFile(file);
                }}
                className="hidden"
            />
            <Button
                type="button"
                variant="outline"
                size="sm"
                className="text-sm font-normal"
                onClick={() => inputRef.current?.click()}
                disabled={isUploading}
            >
                {isUploading ? (
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                ) : (
                    <Upload className="w-4 h-4 mr-2" />
                )}
                {isUploading ? "Uploading..." : "Upload audio file (max 10MB)"}
            </Button>
        </div>
    );
}
