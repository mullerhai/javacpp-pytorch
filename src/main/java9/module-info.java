module org.bytedeco.pytorch {
  requires transitive org.bytedeco.javacpp;
  requires transitive org.bytedeco.openblas;
  // ★ Project Panama SIMD (VectorDistanceKernel / PanamaDistanceKernel) ★
  //
  // jdk.incubator.vector 是 incubating 模块：只有在模块图里被显式
  // requires / --add-modules 时才会被解析。
  //
  //   · 命名模块消费方：本 requires 让 VectorAPI <b>自动生效</b>，
  //     消费方无需任何 --add-modules 参数；
  //   · classpath 消费方（unnamed module）：module-info 被忽略，
  //     PanamaDistanceKernel 反射加载失败 → 自动降级到标量
  //     DistanceKernel，功能不受影响（只是没有 SIMD 加速）。
  //
  // 因此 dataframe 模块「引入依赖即可直接用」，不需要手工加参数。
  requires jdk.incubator.vector;

  exports org.bytedeco.pytorch.global;
  exports org.bytedeco.pytorch.presets;
  exports org.bytedeco.pytorch.cuda;
  exports org.bytedeco.pytorch.gloo;
  exports org.bytedeco.pytorch.rpc;
  exports org.bytedeco.pytorch.data;
  exports org.bytedeco.pytorch.nn;
  exports org.bytedeco.pytorch.jit;
  exports org.bytedeco.pytorch.optim;
  exports org.bytedeco.pytorch.serialize;
  exports org.bytedeco.pytorch.distributed;
  exports org.bytedeco.pytorch.inductor;
  exports org.bytedeco.pytorch.profiler;
  exports org.bytedeco.pytorch;
}
