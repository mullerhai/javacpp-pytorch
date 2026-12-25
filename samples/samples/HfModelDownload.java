/*
 * Model downloader built on our own Transformers Hub client.
 *
 * <p>Everything goes through {@code org.bytedeco.pytorch.llm.hub.HfHub} /
 * {@code HfTransfer} — no curl / wget involved.  The runner:
 *
 * <ol>
 *   <li>resolves the endpoint: {@code --mirror} → {@code https://hf-mirror.com},
 *       otherwise {@code HF_ENDPOINT} / {@code HF_MIRROR} / the official
 *       {@code https://huggingface.co}</li>
 *   <li>falls back to the China mirror automatically when the official endpoint
 *       is unreachable (or vice versa)</li>
 *   <li>renders a live progress bar per file with MiB/s and ETA</li>
 *   <li>resumes partial downloads (the {@code .part} file is kept on failure)</li>
 * </ol>
 *
 * Usage:
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.HfModelDownload \
 *       Qwen/Qwen2.5-VL-3B-Instruct --mirror --out models
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.hub.HfToken;
import org.bytedeco.pytorch.llm.hub.HfTransfer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class HfModelDownload {

    // ---- progress bar ------------------------------------------------------

    /** Renders a single-line progress bar that rewrites itself in place. */
    static final class Bar implements HfHub.DownloadProgress {
        private static final int WIDTH = 28;

        private String filename = "";
        private long total = -1L;
        private long done = 0L;
        private long startMs = 0L;
        private long lastRenderMs = 0L;
        private boolean tty = System.console() != null;

        @Override
        public void onFileStart(String name, long totalBytes) {
            this.filename = name;
            this.total = totalBytes;
            this.done = 0L;
            this.startMs = System.currentTimeMillis();
            render(true);
        }

        @Override
        public void onFileProgress(String name, long bytesDone, long totalBytes) {
            this.filename = name;
            this.done = bytesDone;
            if (totalBytes > 0) this.total = totalBytes;
            render(false);
        }

        @Override
        public void onFileComplete(String name, long totalBytes) {
            this.filename = name;
            if (totalBytes > 0) this.total = totalBytes;
            this.done = this.total > 0 ? this.total : this.done;
            render(true);
            System.out.println();
        }

        @Override
        public void onFileError(String name, String error) {
            System.out.println("\n  !! " + name + " failed: " + error);
        }

        private void render(boolean force) {
            long now = System.currentTimeMillis();
            if (!force && now - lastRenderMs < 120L) return;
            lastRenderMs = now;
            double secs = Math.max(1e-3, (now - startMs) / 1000.0);
            double speed = done / secs;
            StringBuilder sb = new StringBuilder();
            sb.append("  ").append(shortName(filename)).append(" ");
            if (total > 0) {
                int pct = (int) Math.min(100, done * 100 / total);
                int filled = pct * WIDTH / 100;
                sb.append('[');
                for (int i = 0; i < WIDTH; i++) sb.append(i < filled ? '#' : '.');
                sb.append("] ").append(String.format(Locale.ROOT, "%3d%%", pct));
                sb.append(' ').append(fmtBytes(done)).append(" / ").append(fmtBytes(total));
                long eta = speed > 1 ? (long) ((total - done) / speed) : -1;
                sb.append("  ").append(fmtBytes((long) speed)).append("/s");
                if (eta >= 0) sb.append("  ETA ").append(fmtDuration(eta));
            } else {
                sb.append('[');
                int filled = (int) ((done / (8L << 20)) % (WIDTH + 1));
                for (int i = 0; i < WIDTH; i++) sb.append(i < filled ? '#' : '.');
                sb.append("] ").append(fmtBytes(done));
                sb.append("  ").append(fmtBytes((long) speed)).append("/s");
            }
            if (tty) {
                System.out.print("\r" + sb);
                System.out.flush();
            } else {
                // Non-interactive: print a line every 64 MiB.
                long step = 64L << 20;
                if (force || done / step != (done - (1 << 20)) / step) {
                    System.out.println(sb);
                }
            }
        }

        private static String shortName(String n) {
            int i = n.lastIndexOf('/');
            return i < 0 ? n : n.substring(i + 1);
        }
    }

    static String fmtBytes(long b) {
        if (b < 1024) return b + " B";
        double v = b / 1024.0;
        if (v < 1024) return String.format(Locale.ROOT, "%.1f KiB", v);
        v /= 1024.0;
        if (v < 1024) return String.format(Locale.ROOT, "%.1f MiB", v);
        v /= 1024.0;
        if (v < 1024) return String.format(Locale.ROOT, "%.2f GiB", v);
        return String.format(Locale.ROOT, "%.2f TiB", v / 1024.0);
    }

    static String fmtDuration(long sec) {
        if (sec < 60) return sec + "s";
        if (sec < 3600) return (sec / 60) + "m" + (sec % 60) + "s";
        return (sec / 3600) + "h" + ((sec % 3600) / 60) + "m";
    }

    // ---- main --------------------------------------------------------------

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.out.println("usage: HfModelDownload <repo-id> [--mirror] [--endpoint URL] "
                    + "[--out DIR] [--cache DIR] [--revision REV] [--pattern PAT]...");
            System.exit(2);
        }
        String repoId = args[0];
        boolean preferMirror = false;
        String endpoint = null;
        String outDir = null;
        String cacheDir = null;
        String revision = "main";
        List<String> patterns = new ArrayList<>();

        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--mirror": preferMirror = true; break;
                case "--endpoint": endpoint = args[++i]; break;
                case "--out": outDir = args[++i]; break;
                case "--cache": cacheDir = args[++i]; break;
                case "--revision": revision = args[++i]; break;
                case "--pattern": patterns.add(args[++i]); break;
                default:
                    System.out.println("unknown arg: " + args[i]);
            }
        }

        // ---- endpoint resolution + fallback --------------------------------
        List<String> candidates = new ArrayList<>();
        if (endpoint != null) {
            candidates.add(endpoint);
        } else if (preferMirror) {
            candidates.add(HfToken.MIRROR_CN);
            candidates.add(HfToken.DEFAULT_ENDPOINT);
        } else {
            String env = HfToken.resolveEndpoint();
            candidates.add(env);
            if (!HfToken.MIRROR_CN.equals(env)) candidates.add(HfToken.MIRROR_CN);
            else candidates.add(HfToken.DEFAULT_ENDPOINT);
        }

        System.out.println("Repo      : " + repoId);
        System.out.println("Revision  : " + revision);
        System.out.println("Token     : " + HfToken.mask(HfToken.resolve()));
        System.out.println("Endpoints : " + candidates);

        HfTransfer transfer = HfTransfer.create()
                .maxWorkers(8)
                .chunkSize(16 << 20)
                .connectTimeoutMs(20_000)
                .readTimeoutMs(120_000)
                .build();

        Path snapshot = null;
        List<String> tried = new ArrayList<>();
        for (String ep : candidates) {
            System.out.println("\n--- trying endpoint: " + ep + " ---");
            tried.add(ep);
            HfHub.Builder b = HfHub.create()
                    .endpoint(ep)
                    .token(HfToken.resolve())
                    .transfer(transfer)
                    .maxDownloadAttempts(8)
                    .progress(new Bar())
                    .logger(s -> System.out.println("  " + s));
            if (cacheDir != null) b.cacheDir(Path.of(cacheDir));
            HfHub hub = b.build();
            try {
                snapshot = download(hub, repoId, revision, patterns);
                break;
            } catch (IOException e) {
                System.out.println("  endpoint " + ep + " failed: " + e.getMessage());
            }
        }
        if (snapshot == null) {
            System.out.println("\nAll endpoints failed for " + repoId + " (tried " + tried + ")");
            System.exit(1);
        }

        System.out.println("\nSnapshot: " + snapshot.toAbsolutePath());
        listSnapshot(snapshot);

        // Optionally export a flat copy into models/<Org>__<Name>/ for the
        // fromDirectory() loaders used by the samples.
        if (outDir != null) {
            Path out = Path.of(outDir).resolve(repoId.replace('/', '_'));
            copyFlat(snapshot, out);
            System.out.println("Exported : " + out.toAbsolutePath());
        }
    }

    private static Path download(HfHub hub, String repoId, String revision,
                                 List<String> patterns) throws IOException {
        List<String> files = hub.listRepoFiles(repoId, revision, "models");
        System.out.println("  remote files: " + files.size());
        if (files.isEmpty()) {
            throw new IOException("empty repo listing for " + repoId);
        }
        if (patterns.isEmpty()) {
            // Everything needed for inference: config, tokenizer, weights, processor.
            patterns = List.of("*.json", "*.safetensors", "*.txt", "*.jinja", "*.model");
        }
        return hub.downloadRepoFiles(repoId, revision, "models", files, patterns);
    }

    private static void listSnapshot(Path snap) throws IOException {
        try (var s = Files.list(snap)) {
            s.filter(Files::isRegularFile)
             .sorted()
             .forEach(p -> {
                 try {
                     System.out.println("  " + p.getFileName() + "  " + fmtBytes(Files.size(p)));
                 } catch (IOException ignored) {}
             });
        }
    }

    private static void copyFlat(Path snap, Path out) throws IOException {
        Files.createDirectories(out);
        try (var s = Files.list(snap)) {
            for (Path p : s.filter(Files::isRegularFile).toList()) {
                Path dst = out.resolve(p.getFileName().toString());
                Files.copy(p, dst, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            }
        }
    }
}
