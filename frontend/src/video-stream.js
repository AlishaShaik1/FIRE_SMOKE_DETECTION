export async function readVideoStream(response, onProgress) {
  if (!response.body) throw Error("This browser could not open the video stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const chunks = [];
  let pending = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw Error("The video stream ended before the result was ready. Try again.");
      pending += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = pending.indexOf("\n")) !== -1) {
        const line = pending.slice(0, newline);
        pending = pending.slice(newline + 1);
        const event = JSON.parse(line);
        switch (event.type) {
          case "progress":
          case "preview":
          case "encoding":
            onProgress(event);
            break;
          case "video": {
            const bytes = atob(event.data);
            chunks.push(Uint8Array.from(bytes, (byte) => byte.charCodeAt(0)));
            break;
          }
          case "complete":
            if (!chunks.length) throw Error("The server returned an empty video.");
            return {
              blob: new Blob(chunks, { type: "video/mp4" }),
              frames: event.frames,
              fire: event.fire_frames,
              smoke: event.smoke_frames,
              review_priority: event.review_priority,
            };
          case "error":
            throw Error(event.detail || "Video detection failed.");
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
