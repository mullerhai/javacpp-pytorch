/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.vllm.enterprise;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.channels.SelectionKey;
import java.nio.channels.Selector;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * <b>NIO 单线程事件循环 HTTP/1.1 服务器</b>。
 *
 * <h2>为什么自己实现</h2>
 * <p>JDK 自带的 {@code com.sun.net.httpserver.HttpServer} 用
 * <b>阻塞 IO + 线程池</b>：每个连接占一个工作线程。上万并发时：</p>
 * <ul>
 *   <li>需要上万个线程 → 调度开销巨大，GC 压力大；</li>
 *   <li>线程池满了只能排队，客户端表现为「连接被挂住」。</li>
 * </ul>
 *
 * <p>本实现用 <b>单 Selector 事件循环</b>：所有连接的读写都在<b>一个</b>线程里
 * 非阻塞完成。1 万连接的开销 = 1 个事件循环线程 + 每连接一个 SocketChannel
 * + 一个 8KB 起始缓冲区。内存 O(连接数)，常数可控。</p>
 *
 * <h2>事件循环</h2>
 * <pre>
 *   while (running) {
 *       selector.select(50);
 *       for (key : selectedKeys) {
 *           if (key.isAcceptable()) acceptNew();
 *           else if (key.isReadable()) readConn(conn);
 *       }
 *   }
 * </pre>
 */
final class NioHttpServer implements AutoCloseable {

    private final String host;
    private final int requestedPort;
    private final OpenAICompatServer.Handler handler;

    private Selector selector;
    private ServerSocketChannel serverChannel;
    private Thread loopThread;
    private volatile int port;
    private final AtomicBoolean running = new AtomicBoolean(false);

    private final Map<SelectionKey, HttpConnection> connections = new HashMap<>();

    NioHttpServer(String host, int port, OpenAICompatServer.Handler handler) {
        this.host = host;
        this.requestedPort = port;
        this.handler = handler;
    }

    int port() { return port; }

    /** 启动（非阻塞）。 */
    void start() throws IOException {
        selector = Selector.open();
        serverChannel = ServerSocketChannel.open();
        serverChannel.configureBlocking(false);
        // ★ backlog 放大到 8192：上万并发瞬时建立连接时，
        //   默认的 50 会让客户端看到 "Connection refused"。
        serverChannel.bind(new InetSocketAddress(host, requestedPort), 8192);
        port = ((InetSocketAddress) serverChannel.getLocalAddress()).getPort();

        running.set(true);
        loopThread = new Thread(this::eventLoop, "nio-http-loop");
        loopThread.setDaemon(true);
        loopThread.start();
    }

    // ==================================================================
    // 事件循环
    // ==================================================================

    private void eventLoop() {
        while (running.get()) {
            try {
                selector.select(50);
                Iterator<SelectionKey> it = selector.selectedKeys().iterator();
                while (it.hasNext()) {
                    SelectionKey key = it.next();
                    it.remove();
                    if (!key.isValid()) continue;
                    try {
                        if (key.isAcceptable()) {
                            acceptNew();
                        } else if (key.isReadable()) {
                            HttpConnection conn = connections.get(key);
                            if (conn == null) continue;
                            if (!conn.onReadable()) {
                                connections.remove(key);
                                conn.close();
                            }
                        }
                    } catch (Throwable t) {
                        HttpConnection conn = connections.get(key);
                        if (conn != null) {
                            connections.remove(key);
                            conn.close();
                        }
                    }
                }
            } catch (Throwable t) {
                if (running.get()) {
                    System.err.println("[NIO 服务器] 事件循环异常: " + t);
                }
            }
        }
    }

    private void acceptNew() throws IOException {
        SocketChannel ch;
        while ((ch = serverChannel.accept()) != null) {
            ch.configureBlocking(false);
            // ★ 关掉 Nagle：LLM 的流式输出是「一个 token 一个包」，
            //   Nagle 会把小包攒 40ms，直接把流式延迟拉爆。
            ch.socket().setTcpNoDelay(true);
            SelectionKey key = ch.register(selector, SelectionKey.OP_READ);
            HttpConnection conn = new HttpConnection(ch, key, this::onRequestReady);
            connections.put(key, conn);
        }
    }

    /**
     * 请求解析完毕 —— 在事件循环线程里直接交给 handler。
     *
     * <p>handler 内部会阻塞等待推理结果，这是<b>故意</b>的：
     * 因为 handler 只做「提交请求 + 等结果」，推理本身在驱动线程，
     * 阻塞的是虚拟线程而不是事件循环线程。</p>
     *
     * <p>但如果直接在事件循环线程里阻塞等待，会卡住其它连接！</p>
     */
    private void onRequestReady(HttpConnection conn) {
        // ★ 必须派发到虚拟线程池 ★
        // 事件循环线程是单线程，一旦在这里阻塞等待推理结果，
        // 其它上万连接全部卡死 —— 这是本服务器能扛万级并发的关键。
        executor.execute(() -> {
            try {
                OpenAICompatServer.HttpRequest req = new OpenAICompatServer.HttpRequest(
                        conn.method(), conn.path(), conn.headers(), conn.body());
                OpenAICompatServer.HttpResponse res =
                        new OpenAICompatServer.HttpResponse(conn);
                handler.handle(req, res);
            } catch (Throwable t) {
                System.err.println("[NIO 服务器] 处理请求异常: " + t);
            } finally {
                try { conn.close(); } catch (Throwable ignored) {}
            }
        });
    }

    /** 处理请求的线程池（虚拟线程）。 */
    private java.util.concurrent.ExecutorService executor =
            java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor();

    /** 注入 handler 的执行器（由外部设置为虚拟线程池）。 */
    void executor(java.util.concurrent.ExecutorService ex) {
        this.executor = ex;
    }

    @Override
    public void close() {
        running.set(false);
        try {
            if (selector != null) selector.wakeup();
        } catch (Throwable ignored) {
        }
        if (loopThread != null) {
            try { loopThread.join(2000); } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
        for (HttpConnection c : new ArrayDeque<>(connections.values())) {
            c.close();
        }
        connections.clear();
        try { if (serverChannel != null) serverChannel.close(); } catch (Throwable ignored) {}
        try { if (selector != null) selector.close(); } catch (Throwable ignored) {}
        executor.shutdownNow();
    }
}
