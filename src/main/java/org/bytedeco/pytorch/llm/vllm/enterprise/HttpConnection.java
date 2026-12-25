/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.vllm.enterprise;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.SelectionKey;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/**
 * 单个 HTTP 连接的解析 / 写出状态机。
 *
 * <p>采用「<b>持久缓冲区 + 游标</b>」模型：</p>
 * <pre>
 *   buf  : 收到的原始字节（未解析的部分在 [pos, size)）
 *   pos  : 解析游标
 * </pre>
 * <p>每次 {@code onReadable} 把新数据追加到 buf 末尾，然后循环推进解析，
 * 直到「需要更多数据」或「解析完毕」。这样 chunked / Content-Length
 * 两种体长模式可以用同一套代码处理。</p>
 */
final class HttpConnection {

    private final SocketChannel channel;
    private final SelectionKey key;

    /** 接收缓冲区。 */
    private byte[] buf = new byte[8192];
    private int size = 0;   // buf 中有效字节数
    private int pos = 0;    // 解析游标

    private enum Stage { REQUEST_LINE, HEADERS, BODY, DONE }
    private Stage stage = Stage.REQUEST_LINE;

    private String method;
    private String path;
    private final Map<String, String> headers = new HashMap<>();
    private final ByteArrayOutputStream bodyBuf = new ByteArrayOutputStream();

    private long contentLength = 0;
    private boolean chunked = false;
    private int chunkRemaining = 0;
    private boolean chunkDone = false;

    /** 请求解析完毕后的回调。 */
    interface Dispatcher {
        void dispatch(HttpConnection conn);
    }

    private final Dispatcher dispatcher;

    HttpConnection(SocketChannel channel, SelectionKey key, Dispatcher dispatcher) {
        this.channel = channel;
        this.key = key;
        this.dispatcher = dispatcher;
    }

    // ---- 对外访问 ----

    String method() { return method; }
    String path() { return path; }
    Map<String, String> headers() { return headers; }
    String body() { return bodyBuf.toString(StandardCharsets.UTF_8); }
    boolean isDone() { return stage == Stage.DONE; }

    // ==================================================================
    // 读事件
    // ==================================================================

    /**
     * 读取并解析。
     *
     * @return false 表示连接已关闭
     */
    boolean onReadable() throws IOException {
        // 保证缓冲区有空间
        if (size == buf.length) {
            if (pos > 0) {
                System.arraycopy(buf, pos, buf, 0, size - pos);
                size -= pos;
                pos = 0;
            }
            if (size == buf.length) {
                byte[] bigger = new byte[buf.length * 2];
                System.arraycopy(buf, 0, bigger, 0, size);
                buf = bigger;
            }
        }
        ByteBuffer bb = ByteBuffer.wrap(buf, size, buf.length - size);
        int n = channel.read(bb);
        if (n < 0) return false;
        size += n;

        // 推进解析
        while (true) {
            int before = pos;
            boolean progressed = parseStep();
            if (stage == Stage.DONE) {
                dispatcher.dispatch(this);
                return false;
            }
            if (!progressed || pos == before) break;
        }
        return true;
    }

    /**
     * 推进一步解析。
     *
     * @return true 表示消费了数据；false 表示需要更多数据
     */
    private boolean parseStep() {
        switch (stage) {
            case REQUEST_LINE: {
                int eol = findEol(pos);
                if (eol < 0) return false;
                String line = new String(buf, pos, eol - pos, StandardCharsets.ISO_8859_1);
                pos = eol + 2;
                int sp1 = line.indexOf(' ');
                if (sp1 < 0) { stage = Stage.DONE; return true; }
                int sp2 = line.indexOf(' ', sp1 + 1);
                if (sp2 < 0) sp2 = line.length();
                method = line.substring(0, sp1);
                path = line.substring(sp1 + 1, sp2);
                int q = path.indexOf('?');
                if (q >= 0) path = path.substring(0, q);
                stage = Stage.HEADERS;
                return true;
            }
            case HEADERS: {
                int eol = findEol(pos);
                if (eol < 0) return false;
                String line = new String(buf, pos, eol - pos, StandardCharsets.ISO_8859_1);
                pos = eol + 2;
                if (line.isEmpty()) {
                    // 头结束，确定体长
                    String te = headers.get("transfer-encoding");
                    String cl = headers.get("content-length");
                    if (te != null && te.toLowerCase().contains("chunked")) {
                        chunked = true;
                        contentLength = -1;
                    } else if (cl != null) {
                        try {
                            contentLength = Long.parseLong(cl.trim());
                        } catch (NumberFormatException e) {
                            contentLength = 0;
                        }
                    } else {
                        contentLength = 0;
                    }
                    stage = Stage.BODY;
                    return true;
                }
                int c = line.indexOf(':');
                if (c > 0) {
                    headers.put(line.substring(0, c).trim().toLowerCase(),
                            line.substring(c + 1).trim());
                }
                return true;
            }
            case BODY: {
                if (chunked) {
                    return parseChunked();
                }
                long have = bodyBuf.size();
                long need = contentLength - have;
                if (need <= 0) {
                    stage = Stage.DONE;
                    return true;
                }
                int avail = (int) Math.min(need, size - pos);
                if (avail <= 0) return false;
                bodyBuf.write(buf, pos, avail);
                pos += avail;
                if (bodyBuf.size() >= contentLength) {
                    stage = Stage.DONE;
                }
                return true;
            }
            default:
                return false;
        }
    }

    /** chunked 请求体解析。 */
    private boolean parseChunked() {
        if (chunkDone) { stage = Stage.DONE; return true; }
        if (chunkRemaining > 0) {
            int avail = Math.min(chunkRemaining, size - pos);
            if (avail <= 0) return false;
            bodyBuf.write(buf, pos, avail);
            pos += avail;
            chunkRemaining -= avail;
            // 块数据后面还有 \r\n
            if (chunkRemaining == 0) {
                int eol = findEol(pos);
                if (eol < 0) return false;
                pos = eol + 2;
            }
            return true;
        }
        int eol = findEol(pos);
        if (eol < 0) return false;
        String sizeLine = new String(buf, pos, eol - pos, StandardCharsets.ISO_8859_1);
        pos = eol + 2;
        int semi = sizeLine.indexOf(';');
        if (semi >= 0) sizeLine = sizeLine.substring(0, semi);
        int chunkSize;
        try {
            chunkSize = Integer.parseInt(sizeLine.trim(), 16);
        } catch (NumberFormatException e) {
            stage = Stage.DONE;
            return true;
        }
        if (chunkSize == 0) {
            chunkDone = true;
            stage = Stage.DONE;
            return true;
        }
        chunkRemaining = chunkSize;
        return true;
    }

    /** 在 buf 中从 from 开始找 \r\n，返回其位置；找不到返回 -1。 */
    private int findEol(int from) {
        for (int i = from; i < size - 1; i++) {
            if (buf[i] == '\r' && buf[i + 1] == '\n') return i;
        }
        return -1;
    }

    // ==================================================================
    // 写
    // ==================================================================

    /** 直接写字节（阻塞式小写入，量很小）。 */
    void write(byte[] data) throws IOException {
        ByteBuffer bb = ByteBuffer.wrap(data);
        while (bb.hasRemaining()) {
            channel.write(bb);
        }
    }

    void close() {
        try { key.cancel(); } catch (Throwable ignored) {}
        try { channel.close(); } catch (Throwable ignored) {}
    }
}
