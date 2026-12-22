export interface Point {
  x: number;
  y: number;
}

export type DirectionSign = 1 | -1;
export type BoundaryMode = "LINE" | "ZONE";
export type AnchorMode = "CENTER" | "FEET";

export interface CountingBoundary {
  p1: Point;
  p2: Point;
  direction_sign: DirectionSign;
}

export interface CountingZone {
  corners: [Point, Point, Point, Point];
  direction_sign: DirectionSign;
  direction_angle_deg?: number | null;
}

export interface VideoUploadResponse {
  video_id: string;
  width: number;
  height: number;
  fps: number;
  duration_sec: number;
  estimated_frames: number;
  rotation_degrees: number;
  codec_name: string;
  file_size_mb: number;
  preview_url: string;
  default_boundary: CountingBoundary;
  default_zone: CountingZone;
}

export interface CrossingEvent {
  event_id: number;
  track_id: number;
  direction: "IN" | "OUT";
  frame_index: number;
  timestamp_sec: number;
  crossing_point: Point;
}

export interface HardwareEnvironment {
  hosting_platform: string;
  os_platform: string;
  cpu_model: string;
  logical_cpus: number;
  effective_vcpus: number;
  total_ram_mb: number;
  container_ram_limit_mb: number | null;
  onnx_threads_configured: number;
}

export interface Telemetry {
  total_processing_sec: number;
  inference_sec: number;
  encoding_sec: number;
  frames_processed: number;
  effective_fps: number;
  used_trajectory_cache: boolean;
  peak_rss_mb: number;
  detector_model: string;
  tracker_model: string;
  hardware: HardwareEnvironment;
}

export interface CountingResult {
  total_in: number;
  total_out: number;
  hysteresis_px: number;
  fps: number;
  total_frames: number;
  events: CrossingEvent[];
}

export type JobStatus = "QUEUED" | "PROCESSING" | "COMPLETED" | "FAILED";

export interface JobStatusResponse {
  job_id: string;
  video_id: string;
  status: JobStatus;
  progress: number;
  stage_message: string;
  mode: BoundaryMode;
  anchor_mode: AnchorMode;
  boundary: CountingBoundary | null;
  zone: CountingZone | null;
  annotated_video_url: string | null;
  result: CountingResult | null;
  telemetry: Telemetry | null;
  error_message: string | null;
}

export interface HealthResponse {
  status: string;
  model_ready: boolean;
  model_path: string;
  max_upload_mb: number;
  max_duration_sec: number;
  hardware: HardwareEnvironment;
}
