import type {
  AnchorMode,
  BoundaryMode,
  CountingBoundary,
  CountingZone,
  HealthResponse,
  JobStatusResponse,
  VideoUploadResponse,
} from "../types/contracts";

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item) =>
          typeof item === "object" && item !== null && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item),
        )
        .join("; ");
    }
  } catch {
    // Fallback to HTTP status text
  }
  return `Request failed with status ${res.status} (${res.statusText || "Error"})`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/v1/health");
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return (await res.json()) as HealthResponse;
}

export function uploadVideoFile(
  file: File,
  replaceVideoId: string | null,
  onProgress: (fraction: number) => void,
): Promise<VideoUploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/v1/videos");

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && evt.total > 0) {
        onProgress(Math.min(1, evt.loaded / evt.total));
      }
    };

    xhr.onload = () => {
      try {
        const parsed = JSON.parse(xhr.responseText) as
          | VideoUploadResponse
          | { detail?: string };
        if (xhr.status >= 200 && xhr.status < 300 && "video_id" in parsed) {
          onProgress(1);
          resolve(parsed);
        } else {
          const msg =
            "detail" in parsed && typeof parsed.detail === "string"
              ? parsed.detail
              : `Upload failed (HTTP ${xhr.status}).`;
          reject(new Error(msg));
        }
      } catch {
        reject(new Error(`Unexpected upload response (HTTP ${xhr.status}).`));
      }
    };

    xhr.onerror = () => {
      reject(new Error("Network error while uploading video file."));
    };

    const form = new FormData();
    form.append("file", file);
    if (replaceVideoId) {
      form.append("replace_video_id", replaceVideoId);
    }
    xhr.send(form);
  });
}

export async function submitCountingJob(
  videoId: string,
  mode: BoundaryMode,
  anchorMode: AnchorMode,
  boundary: CountingBoundary,
  zone: CountingZone,
  useCache: boolean,
): Promise<JobStatusResponse> {
  const res = await fetch("/api/v1/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      video_id: videoId,
      mode,
      anchor_mode: anchorMode,
      boundary: mode === "LINE" ? boundary : null,
      zone: mode === "ZONE" ? zone : null,
      use_cache: useCache,
    }),
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return (await res.json()) as JobStatusResponse;
}

export async function fetchJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return (await res.json()) as JobStatusResponse;
}

export function monitorJobUntilFinished(
  jobId: string,
  onUpdate: (job: JobStatusResponse) => void,
  onError: (message: string) => void,
): () => void {
  let closed = false;
  let pollTimer: number | null = null;
  let source: EventSource | null = null;

  const stopAll = () => {
    closed = true;
    if (source) {
      source.close();
      source = null;
    }
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
  };

  const startPollingFallback = () => {
    const tick = async () => {
      if (closed) return;
      try {
        const job = await fetchJobStatus(jobId);
        if (closed) return;
        onUpdate(job);
        if (job.status === "COMPLETED" || job.status === "FAILED") {
          stopAll();
          return;
        }
        pollTimer = window.setTimeout(tick, 500);
      } catch (err) {
        if (!closed) {
          onError(err instanceof Error ? err.message : "Failed to poll job status.");
          stopAll();
        }
      }
    };
    void tick();
  };

  try {
    source = new EventSource(`/api/v1/jobs/${encodeURIComponent(jobId)}/events`);
    source.onmessage = (evt) => {
      if (closed) return;
      try {
        const job = JSON.parse(evt.data) as JobStatusResponse;
        onUpdate(job);
        if (job.status === "COMPLETED" || job.status === "FAILED") {
          stopAll();
        }
      } catch {
        // Ignore malformed heartbeat
      }
    };
    source.onerror = () => {
      if (closed) return;
      if (source) {
        source.close();
        source = null;
      }
      startPollingFallback();
    };
  } catch {
    startPollingFallback();
  }

  return stopAll;
}

export async function resetBackendSession(videoId: string | null): Promise<void> {
  const res = await fetch("/api/v1/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ video_id: videoId }),
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
}
