/**
 * readWavInfo and readWavSlice on WAVs built in memory with wavFromPcm, so
 * none of these tests need ffmpeg.
 */
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { readWavInfo, readWavSlice, wavFromPcm, type WavInfo } from "../src/audio.js";
import { tempDir } from "./helpers.js";

const RATE = 16000;
const BYTES_PER_SEC = RATE * 2;

/** `seconds` of 16-bit mono PCM where every sample is its own index (mod 2^15), so slices are easy to check. */
function pcm(seconds: number): Buffer {
  const samples = Math.round(seconds * RATE);
  const buf = Buffer.alloc(samples * 2);
  for (let i = 0; i < samples; i++) buf.writeInt16LE(i % 32768, i * 2);
  return buf;
}

function write(bytes: Buffer, name = "audio.wav"): string {
  const path = join(tempDir("clipy-wav-test-"), name);
  writeFileSync(path, bytes);
  return path;
}

/** One RIFF chunk: id, length (the body's, unless given), body, and the pad byte an odd length needs. */
function chunk(id: string, body: Buffer, declaredLen = body.length): Buffer {
  const head = Buffer.alloc(8);
  head.write(id, 0, "ascii");
  head.writeUInt32LE(declaredLen, 4);
  return Buffer.concat([head, body, body.length % 2 ? Buffer.alloc(1) : Buffer.alloc(0)]);
}

/** A RIFF/WAVE file holding the given chunks, in order. */
function riff(chunks: Buffer[], riffLen?: number): Buffer {
  const body = Buffer.concat(chunks);
  const head = Buffer.alloc(12);
  head.write("RIFF", 0, "ascii");
  head.writeUInt32LE(riffLen ?? 4 + body.length, 4);
  head.write("WAVE", 8, "ascii");
  return Buffer.concat([head, body]);
}

/** The `fmt ` chunk body wavFromPcm writes (16 kHz, mono, 16-bit PCM). */
const FMT_BODY = wavFromPcm(Buffer.alloc(0)).subarray(20, 36);

describe("readWavInfo", () => {
  it("reads a plain file from wavFromPcm", async () => {
    const audio = pcm(2.5);
    const info = await readWavInfo(write(wavFromPcm(audio)));
    expect(info).toEqual<WavInfo>({
      sampleRate: RATE,
      channels: 1,
      bitsPerSample: 16,
      dataOffset: 44,
      dataBytes: audio.length,
      durationSec: 2.5,
    });
  });

  it("skips an odd-length LIST chunk before fmt, padding byte included", async () => {
    const audio = pcm(1);
    // "abc" is 3 bytes, so the chunk carries one pad byte that is not in its length.
    const file = riff([chunk("LIST", Buffer.from("abc")), chunk("fmt ", FMT_BODY), chunk("data", audio)]);
    const info = await readWavInfo(write(file));
    expect(info.sampleRate).toBe(RATE);
    expect(info.channels).toBe(1);
    expect(info.bitsPerSample).toBe(16);
    // 12 (RIFF) + 8 + 3 + 1 pad (LIST) + 8 + 16 (fmt ) + 8 (data header)
    expect(info.dataOffset).toBe(56);
    expect(info.dataBytes).toBe(audio.length);
    expect(info.durationSec).toBe(1);
  });

  it("takes the file size when the data length is the 0xFFFFFFFF streaming placeholder", async () => {
    const audio = pcm(1.5);
    const file = riff([chunk("fmt ", FMT_BODY), chunk("data", audio, 0xffffffff)], 0xffffffff);
    const info = await readWavInfo(write(file));
    expect(info.dataOffset).toBe(44);
    expect(info.dataBytes).toBe(audio.length);
    expect(info.durationSec).toBe(1.5);
  });

  it("rejects a file that is not RIFF", async () => {
    const path = write(Buffer.from("ID3\x04\x00 this is an mp3, not a wav, and it is long enough"), "song.mp3");
    await expect(readWavInfo(path)).rejects.toThrow(/is not a WAV file/);
  });

  it("rejects a RIFF file that is not WAVE", async () => {
    const file = Buffer.from(wavFromPcm(pcm(0.1)));
    file.write("AVI ", 8, "ascii");
    await expect(readWavInfo(write(file))).rejects.toThrow(/is not a WAV file/);
  });

  it("rejects a data chunk that comes before fmt", async () => {
    const file = riff([chunk("data", pcm(0.5)), chunk("fmt ", FMT_BODY)]);
    await expect(readWavInfo(write(file))).rejects.toThrow(/has no PCM data chunk/);
  });

  it("rejects a file with fmt but no data chunk", async () => {
    const file = riff([chunk("fmt ", FMT_BODY)]);
    await expect(readWavInfo(write(file))).rejects.toThrow(/has no PCM data chunk/);
  });

  it("reads an empty data chunk as 0 s", async () => {
    const info = await readWavInfo(write(wavFromPcm(Buffer.alloc(0))));
    expect(info.dataBytes).toBe(0);
    expect(info.durationSec).toBe(0);
  });

  it("reads a data length of 0 as 0 s, even when audio bytes follow it", async () => {
    // Current behaviour, pinned here on purpose: the declared length wins over
    // the file size when it is the smaller of the two. See the PR for why.
    const file = riff([chunk("fmt ", FMT_BODY), chunk("data", pcm(1), 0)]);
    const info = await readWavInfo(write(file));
    expect(info.dataOffset).toBe(44);
    expect(info.dataBytes).toBe(0);
    expect(info.durationSec).toBe(0);
  });
});

describe("readWavSlice", () => {
  const audio = pcm(4);
  async function fourSeconds(): Promise<{ path: string; info: WavInfo }> {
    const path = write(wavFromPcm(audio));
    return { path, info: await readWavInfo(path) };
  }

  it("cuts the requested span as its own WAV", async () => {
    const { path, info } = await fourSeconds();
    const slice = await readWavSlice(path, info, 1, 2);
    expect(slice.subarray(0, 4).toString("ascii")).toBe("RIFF");
    expect(slice.readUInt32LE(40)).toBe(2 * BYTES_PER_SEC);
    expect(slice.subarray(44)).toEqual(audio.subarray(1 * BYTES_PER_SEC, 3 * BYTES_PER_SEC));
    // The slice is itself a readable WAV.
    const again = await readWavInfo(write(slice));
    expect(again.durationSec).toBe(2);
  });

  it("clamps a span that runs past the end", async () => {
    const { path, info } = await fourSeconds();
    const slice = await readWavSlice(path, info, 3, 5);
    expect(slice.readUInt32LE(40)).toBe(1 * BYTES_PER_SEC);
    expect(slice.subarray(44)).toEqual(audio.subarray(3 * BYTES_PER_SEC));
  });

  it("clamps a span that starts before 0", async () => {
    const { path, info } = await fourSeconds();
    const slice = await readWavSlice(path, info, -1, 2);
    // [-1, 1) becomes [0, 1): the end stays where the caller put it.
    expect(slice.readUInt32LE(40)).toBe(1 * BYTES_PER_SEC);
    expect(slice.subarray(44)).toEqual(audio.subarray(0, 1 * BYTES_PER_SEC));
  });

  it("is an empty WAV when the span lies wholly past the end", async () => {
    const { path, info } = await fourSeconds();
    const slice = await readWavSlice(path, info, 10, 2);
    expect(slice.length).toBe(44);
    expect(slice.readUInt32LE(40)).toBe(0);
  });

  it("reads from the data offset, not byte 44, when a chunk comes before fmt", async () => {
    const path = write(riff([chunk("LIST", Buffer.from("abc")), chunk("fmt ", FMT_BODY), chunk("data", audio)]));
    const info = await readWavInfo(path);
    const slice = await readWavSlice(path, info, 2, 1);
    expect(slice.subarray(44)).toEqual(audio.subarray(2 * BYTES_PER_SEC, 3 * BYTES_PER_SEC));
  });
});
