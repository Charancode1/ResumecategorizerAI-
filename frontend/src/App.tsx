import { ChangeEvent, FormEvent, useRef, useState } from "react";

interface ClassifyResult {
  category: string;
  confidence: number;
  needs_review: boolean;
  explanation: string;
}

const MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024;

function formatFileSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function App() {
  const [resumeText, setResumeText] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [result, setResult] = useState<ClassifyResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Unsupported file format. Please select a PDF (.pdf) file.");
      event.target.value = "";
      return;
    }

    if (file.size > MAX_FILE_SIZE_BYTES) {
      setError("File size exceeds the 5 MB limit.");
      event.target.value = "";
      return;
    }

    if (file.size === 0) {
      setError("The selected PDF file is empty.");
      event.target.value = "";
      return;
    }

    setSelectedFile(file);
    setError(null);
    setResult(null);
  }

  function handleRemoveFile() {
    setSelectedFile(null);
    setError(null);
    setResult(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const trimmed = resumeText.trim();
    if (!selectedFile && !trimmed) {
      setError("Please upload a PDF resume or paste resume text before classifying.");
      setResult(null);
      return;
    }

    setError(null);
    setResult(null);
    setIsLoading(true);

    try {
      let response: Response;
      if (selectedFile) {
        const formData = new FormData();
        formData.append("file", selectedFile);
        response = await fetch("/api/classify", {
          method: "POST",
          body: formData,
        });
      } else {
        response = await fetch("/api/classify", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ resume_text: trimmed }),
        });
      }

      if (!response.ok) {
        let message = `Request failed with status ${response.status}.`;
        try {
          const errorBody = (await response.json()) as { detail?: string };
          if (errorBody.detail) {
            message = errorBody.detail;
          }
        } catch {
          // Keep fallback HTTP status message when error body is not JSON.
        }
        throw new Error(message);
      }

      const data = (await response.json()) as ClassifyResult;
      setResult(data);
    } catch (err) {
      const message =
        err instanceof Error && err.message
          ? err.message
          : "Unable to reach the classification service.";
      setError(message);
    } finally {
      setIsLoading(false);
    }
  }

  function handleClear() {
    setResumeText("");
    setSelectedFile(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  const confidencePercent = result
    ? Math.min(100, Math.max(0, Math.round(result.confidence * 100)))
    : 0;

  return (
    <main className="min-h-screen bg-slate-50 text-slate-900 px-4 py-8 sm:py-12">
      <div className="mx-auto max-w-2xl space-y-6">
        <header className="space-y-2 text-center sm:text-left">
          <h1 className="text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">
            AI Resume Classifier
          </h1>
          <p className="text-sm text-slate-600 sm:text-base">
            Upload a PDF resume or paste resume text below to classify it into
            Software Engineer, Data Analyst, Product Manager, or Designer.
          </p>
        </header>

        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7">
          <form onSubmit={handleSubmit} className="space-y-5">
            <div className="space-y-2">
              <span className="block text-sm font-medium text-slate-700">
                Upload PDF Resume
              </span>
              <input
                ref={fileInputRef}
                id="resume-file"
                type="file"
                accept=".pdf,application/pdf"
                onChange={handleFileChange}
                disabled={isLoading}
                className="sr-only"
              />

              <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50/70 p-4">
                {selectedFile ? (
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium text-slate-900">
                        {selectedFile.name}
                      </p>
                      <p className="text-xs text-slate-500">
                        {formatFileSize(selectedFile.size)}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={handleRemoveFile}
                      disabled={isLoading}
                      className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 focus:outline-none focus:ring-2 focus:ring-slate-400 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      Remove
                    </button>
                  </div>
                ) : (
                  <div className="flex flex-col items-start justify-between gap-3 sm:flex-row sm:items-center">
                    <p className="text-xs text-slate-600 sm:text-sm">
                      Select a PDF (.pdf) resume, up to 5 MB.
                    </p>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      disabled={isLoading}
                      className="inline-flex shrink-0 items-center justify-center rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      Choose PDF
                    </button>
                  </div>
                )}
              </div>
            </div>

            <div className="relative flex items-center">
              <div className="w-full border-t border-slate-200" />
              <span className="shrink-0 bg-white px-3 text-xs font-medium uppercase tracking-wider text-slate-400">
                or paste text
              </span>
              <div className="w-full border-t border-slate-200" />
            </div>

            <div className="space-y-2">
              <label
                htmlFor="resume-text"
                className="block text-sm font-medium text-slate-700"
              >
                Resume Text
              </label>
              <textarea
                id="resume-text"
                rows={8}
                value={resumeText}
                onChange={(e) => {
                  setResumeText(e.target.value);
                  if (error) setError(null);
                }}
                disabled={isLoading || Boolean(selectedFile)}
                placeholder={
                  selectedFile
                    ? "Remove the selected PDF file above to paste resume text instead."
                    : "Paste skills, experience, and summary from a resume..."
                }
                className="w-full rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 disabled:cursor-not-allowed disabled:bg-slate-100"
              />
            </div>

            {error && (
              <div
                role="alert"
                className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
              >
                {error}
              </div>
            )}

            <div className="flex flex-col gap-3 sm:flex-row">
              <button
                type="submit"
                disabled={isLoading}
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-offset-2 disabled:cursor-not-allowed disabled:bg-indigo-400"
              >
                {isLoading && (
                  <span
                    aria-hidden="true"
                    className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent"
                  />
                )}
                {isLoading ? "Classifying..." : "Classify Resume"}
              </button>

              <button
                type="button"
                onClick={handleClear}
                disabled={
                  isLoading || (!resumeText && !selectedFile && !result && !error)
                }
                className="inline-flex items-center justify-center rounded-xl border border-slate-300 bg-white px-5 py-2.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 focus:outline-none focus:ring-2 focus:ring-slate-400 focus:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Clear
              </button>
            </div>
          </form>
        </section>

        {result && (
          <section
            aria-live="polite"
            className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7 space-y-5"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Predicted Job Category
                </p>
                <h2 className="mt-1 text-2xl font-bold text-slate-900">
                  {result.category}
                </h2>
              </div>

              {result.needs_review && (
                <span className="inline-flex items-center rounded-full border border-amber-300 bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-800">
                  Needs Review
                </span>
              )}
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
                <span className="font-medium text-slate-700">Confidence</span>
                <span className="font-semibold text-slate-900">
                  {confidencePercent}%
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    result.needs_review ? "bg-amber-500" : "bg-indigo-600"
                  }`}
                  style={{ width: `${confidencePercent}%` }}
                />
              </div>
            </div>

            <div className="rounded-xl bg-slate-50 p-4">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Explanation
              </p>
              <p className="mt-1 text-sm leading-relaxed text-slate-700">
                {result.explanation}
              </p>
            </div>
          </section>
        )}
      </div>
    </main>
  );
}

export default App;
