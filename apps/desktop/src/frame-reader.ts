import { closeSync, openSync, readSync } from "node:fs";
import { desktopCapturer, nativeImage, screen } from "electron";
import {
  SHM_HEADER_BYTES,
  parseFrameHeader,
  type EncodedFrame,
} from "@openspacedive/core";

export interface FrameReaderOptions {
  maxEdge: number;
  jpegQuality: number;
  onWarn?: (message: string) => void;
}

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Reads the latest frame from the Rust driver's seqlock shared buffer file via OS page cache
 * (zero native C++ addon required), and falls back to Chromium's `desktopCapturer` when the
 * driver's native capture stream isn't active (e.g. Windows prior to native WGC, or --stub).
 */
export class FrameReader {
  private shmPath: string | null = null;
  private fd: number | null = null;
  private fallbackSeq = 0;

  constructor(private readonly options: FrameReaderOptions) {}

  setShmPath(path: string | null): void {
    if (this.shmPath === path) return;
    this.close();
    this.shmPath = path;
  }

  close(): void {
    if (this.fd !== null) {
      try {
        closeSync(this.fd);
      } catch {
        // ignore
      }
      this.fd = null;
    }
  }

  private readFromShm(targetMaxEdge: number, targetQuality: number): EncodedFrame | null {
    if (!this.shmPath) return null;
    try {
      if (this.fd === null) {
        this.fd = openSync(this.shmPath, "r");
      }
      const headerBuf = Buffer.allocUnsafe(SHM_HEADER_BYTES);
      const headerView = new DataView(headerBuf.buffer, headerBuf.byteOffset, headerBuf.byteLength);

      for (let attempt = 0; attempt < 4; attempt++) {
        const n1 = readSync(this.fd, headerBuf, 0, SHM_HEADER_BYTES, 0);
        if (n1 < SHM_HEADER_BYTES) return null;
        const hdr = parseFrameHeader(headerView);
        if (!hdr || hdr.width === 0 || hdr.height === 0) continue;

        const payloadBytes = hdr.width * hdr.height * 4;
        const pixels = Buffer.allocUnsafe(payloadBytes);
        let offset = 0;
        while (offset < payloadBytes) {
          const got = readSync(this.fd, pixels, offset, payloadBytes - offset, SHM_HEADER_BYTES + offset);
          if (got <= 0) return null;
          offset += got;
        }

        // Verify seqlock stayed identical across the read.
        const n2 = readSync(this.fd, headerBuf, 0, SHM_HEADER_BYTES, 0);
        if (n2 < SHM_HEADER_BYTES) return null;
        const hdr2 = parseFrameHeader(headerView);
        if (!hdr2 || hdr2.seq !== hdr.seq) continue;

        if (hdr.format === "rgba8") {
          // Electron nativeImage.createFromBitmap expects BGRA byte order.
          for (let i = 0; i < payloadBytes; i += 4) {
            const r = pixels[i]!;
            pixels[i] = pixels[i + 2]!;
            pixels[i + 2] = r;
          }
        }

        let img = nativeImage.createFromBitmap(pixels, {
          width: hdr.width,
          height: hdr.height,
        });
        const longest = Math.max(hdr.width, hdr.height);
        if (longest > targetMaxEdge) {
          const scale = targetMaxEdge / longest;
          img = img.resize({ width: Math.max(2, Math.round(hdr.width * scale)), quality: "good" });
        }
        const outSize = img.getSize();
        const jpeg = img.toJPEG(targetQuality);
        const thumbW = Math.min(400, outSize.width);
        const thumb = img.resize({ width: thumbW, quality: "good" }).toJPEG(48);
        return {
          seq: Number(hdr.seq),
          width: outSize.width,
          height: outSize.height,
          jpegBase64: jpeg.toString("base64"),
          thumbBase64: thumb.toString("base64"),
          tsMs: Date.now(),
        };
      }
    } catch {
      this.close();
    }
    return null;
  }

  private async readFromDesktopCapturer(targetMaxEdge: number, targetQuality: number): Promise<EncodedFrame | null> {
    const retryDelaysMs = [250, 400, 500, 600, 800];
    let lastReason = "unknown";

    for (let attempt = 0; attempt <= retryDelaysMs.length; attempt++) {
      try {
        const display = screen.getPrimaryDisplay();
        const dw = display.bounds.width;
        const dh = display.bounds.height;
        const longest = Math.max(dw, dh);
        const scale = longest > targetMaxEdge ? targetMaxEdge / longest : 1;
        const width = Math.max(2, Math.round(dw * scale));
        const height = Math.max(2, Math.round(dh * scale));
        const sources = await desktopCapturer.getSources({
          types: ["screen"],
          thumbnailSize: { width, height },
        });
        const displayId = String(display.id);
        const src =
          sources.find((s) => s.display_id === displayId && !s.thumbnail.isEmpty()) ??
          sources.find((s) => !s.thumbnail.isEmpty());
        if (src) {
          const size = src.thumbnail.getSize();
          const jpeg = src.thumbnail.toJPEG(targetQuality);
          const thumbW = Math.min(400, size.width);
          const thumb = src.thumbnail.resize({ width: thumbW, quality: "good" }).toJPEG(48);
          this.fallbackSeq += 2;
          return {
            seq: this.fallbackSeq,
            width: size.width,
            height: size.height,
            jpegBase64: jpeg.toString("base64"),
            thumbBase64: thumb.toString("base64"),
            tsMs: Date.now(),
          };
        }
        lastReason = `sources=${sources.length}, thumbnails empty`;
      } catch (err) {
        lastReason = err instanceof Error ? err.message : String(err);
      }

      if (attempt < retryDelaysMs.length) {
        await sleep(retryDelaysMs[attempt]!);
      }
    }

    const msg = `desktopCapturer failed after ${retryDelaysMs.length + 1} attempts: ${lastReason}`;
    console.error(`[frame-reader] ${msg}`);
    this.options.onWarn?.(msg);
    return null;
  }

  async latest(opts?: { maxEdge?: number; jpegQuality?: number }): Promise<EncodedFrame | null> {
    const targetMaxEdge = opts?.maxEdge ?? this.options.maxEdge;
    const targetQuality = opts?.jpegQuality ?? this.options.jpegQuality;
    const shm = this.readFromShm(targetMaxEdge, targetQuality);
    if (shm) return shm;
    return this.readFromDesktopCapturer(targetMaxEdge, targetQuality);
  }
}
