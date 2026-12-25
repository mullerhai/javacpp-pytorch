/*
 * 独立的 JavaCPP 头文件解析驱动。
 *
 * Maven 的 javacpp-maven-plugin 会自动做这件事，但那个流程会把整个
 * preset 体系（包括 cpython 等 peer preset）的 native 构建也拉进来，
 * 在只想重新生成 pytorch 的 glue 时太重、也容易因为 peer preset 的
 * 失败而中断。
 *
 * 这里只做「解析 + 生成 Java 源码」这一步：
 *
 *   java -cp <javacpp>:<preset classes> ParseDriver <输出目录> <preset 类名>...
 *
 * 解析结果（.java + .cpp）写到输出目录，随后交给 javac / Builder。
 */
import org.bytedeco.javacpp.tools.Parser;

public class ParseDriver {
    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("usage: ParseDriver <outputDir> <presetClass>...");
            System.exit(1);
        }
        String outputDir = args[0];
        String[] classes = new String[args.length - 1];
        System.arraycopy(args, 1, classes, 0, classes.length);

        // 解析出来的头文件路径要能被 Parser 找到：preset 里的
        // @Platform(includepath=...) 会被写进 Properties。
        java.util.Properties props = new java.util.Properties();
        props.put("platform.includepath", System.getProperty("torch.include", ""));
        // Parser 会用 platform.properties 去查 Loader 的属性缓存
        // （org.bytedeco.javacpp.properties），没有它会抛
        //   NullPointerException: Cannot invoke "String.length()" because "regex" is null
        String platform = System.getProperty("javacpp.platform", "macosx-arm64");
        props.put("platform", platform);
        props.put("platform.properties", platform);
        props.put("platform.root", "");
        props.put("platform.compiler", "");
        props.put("platform.extension", "");
        // ClassProperties 用它切分 include/link 等路径列表，缺了会 NPE。
        props.put("platform.path.separator", java.io.File.pathSeparator);

        Parser parser = new Parser(
                org.bytedeco.javacpp.tools.Logger.create(ParseDriver.class),
                props);

        for (String c : classes) {
            Class<?> clazz = Class.forName(c);
            System.out.println("== parsing " + c + " ==");
            parser.parse(outputDir, new String[0], clazz);
        }
    }
}
