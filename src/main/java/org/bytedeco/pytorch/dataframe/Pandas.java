package org.bytedeco.pytorch.dataframe;

import java.io.*;
import java.nio.file.*;
import java.time.*;
import java.time.format.DateTimeFormatter;
import java.time.temporal.ChronoUnit;
import java.time.temporal.TemporalUnit;
import java.util.*;
import java.util.function.Consumer;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.dataframe.csv.CsvOptions;
import org.bytedeco.pytorch.dataframe.csv.CsvReader;
import org.bytedeco.pytorch.dataframe.csv.CsvWriter;
import org.bytedeco.pytorch.dataframe.dtype.ImageData;
import org.bytedeco.pytorch.dataframe.dtype.TensorData;
import org.bytedeco.pytorch.dataframe.excel.ExcelOptions;
import org.bytedeco.pytorch.dataframe.excel.ExcelReader;
import org.bytedeco.pytorch.dataframe.excel.ExcelWriter;
import org.bytedeco.pytorch.dataframe.hdf5.Hdf5Options;
import org.bytedeco.pytorch.dataframe.hdf5.Hdf5Reader;
import org.bytedeco.pytorch.dataframe.hdf5.Hdf5Writer;
import org.bytedeco.pytorch.dataframe.io.*;
import org.bytedeco.pytorch.dataframe.json.JsonOptions;
import org.bytedeco.pytorch.dataframe.json.JsonReader;
import org.bytedeco.pytorch.dataframe.json.JsonWriter;
import org.bytedeco.pytorch.dataframe.lance.LanceDataset;
import org.bytedeco.pytorch.dataframe.media.MediaBridge;
import org.bytedeco.pytorch.dataframe.media.MediaInterop;
import org.bytedeco.pytorch.dataframe.media.MultimodalIO;
import org.bytedeco.pytorch.dataframe.milvus.Milvus;
import org.bytedeco.pytorch.dataframe.milvus.MilvusOptions;
import org.bytedeco.pytorch.dataframe.mongo.Mongo;
import org.bytedeco.pytorch.dataframe.mongo.MongoOptions;
import org.bytedeco.pytorch.dataframe.opensearch.OpenSearch;
import org.bytedeco.pytorch.dataframe.opensearch.OpenSearchOptions;
import org.bytedeco.pytorch.dataframe.pgvector.PgVector;
import org.bytedeco.pytorch.dataframe.pgvector.PgVectorOptions;
import org.bytedeco.pytorch.dataframe.pickle.PandasDataFramePickle;
import org.bytedeco.pytorch.dataframe.pickle.PickleOptions;
import org.bytedeco.pytorch.dataframe.redis.Redis;
import org.bytedeco.pytorch.dataframe.redis.RedisOptions;
import org.bytedeco.pytorch.dataframe.sql.SqlOptions;
import org.bytedeco.pytorch.dataframe.sql.SqlReader;
import org.bytedeco.pytorch.dataframe.sql.SqlWriter;
import org.bytedeco.pytorch.dataframe.sql.Sqlite;
import org.bytedeco.pytorch.dataframe.vectorstore.VectorMetric;
import org.bytedeco.pytorch.dataframe.vectorstore.VectorStore;
import org.bytedeco.pytorch.dataframe.vectorstore.VectorStores;
import org.bytedeco.pytorch.utils.kafka.Kafka;
import org.bytedeco.pytorch.utils.kafka.KafkaFile;
import org.bytedeco.pytorch.utils.kafka.KafkaOptions;

/**
 * Pandas — global static facade that mirrors the {@code pd} namespace from Python's
 * pandas library. Most methods are direct delegations to {@link DataFrame}'s static
 * API, plus a set of pandas-idiomatic aliases ({@code concat}, {@code merge},
 * {@code date_range}, {@code Series}, {@code Timestamp}, etc.).
 *
 * <p>Design goals:
 * <ul>
 *   <li>Drop-in for callers used to {@code pd.read_csv(...)} / {@code pd.DataFrame(...)}.</li>
 *   <li>Always returns a {@link DataFrame} (or wrapped value) so downstream code can
 *       chain without learning a new type system.</li>
 *   <li>Never modifies {@link DataFrame}; this class is a pure facade.</li>
 * </ul>
 *
 * <p>Example:
 * <pre>
 *   DataFrame df = Pandas.read_csv("data.csv");
 *   DataFrame top = Pandas.read_parquet("a.parquet").head(10);
 *   DataFrame dates = Pandas.date_range("2024-01-01", "2024-12-31", "D");
 *   DataFrame merged = Pandas.merge(left, right, "id", "id", "inner");
 * </pre>
 */
public final class Pandas {

    private Pandas() {
        // utility class - not instantiable
    }

    // =====================================================================
    // 1. Construction
    // =====================================================================

    /** pd.DataFrame() — empty frame. */
    public static DataFrame DataFrame() {
        return DataFrame.create();
    }

    /** pd.DataFrame(data) where data is a list-of-maps (records). */
    public static DataFrame DataFrame(List<Map<String, Object>> records) {
        return DataFrame.fromRecords(records);
    }

    /** pd.DataFrame(columns, dtypes) — empty frame with typed columns. */
    public static DataFrame DataFrame(Map<String, Column.DType> schema) {
        DataFrame df = DataFrame.create();
        if (schema != null) {
            for (Map.Entry<String, Column.DType> e : schema.entrySet()) {
                df.addColumn(e.getKey(), e.getValue());
            }
        }
        return df;
    }

    /** pd.DataFrame(columns) — empty frame with string columns. */
    public static DataFrame DataFrame(String... columnNames) {
        DataFrame df = DataFrame.create();
        if (columnNames != null) {
            for (String n : columnNames) df.addColumn(n, Column.DType.STRING);
        }
        return df;
    }

    /** pd.DataFrame(List<Column>) — from a list of typed columns. */
    public static DataFrame DataFrame(List<Column> cols, boolean dummy) {
        return DataFrame.create(cols);
    }

    // =====================================================================
    // 2. I/O: read_* family
    // =====================================================================

    /** pd.read_csv — alias of {@link DataFrame#readCsv(String)}. */
    public static DataFrame read_csv(String path) throws Exception {
        return DataFrame.readCsv(path);
    }

    public static DataFrame read_csv(String path, boolean header, char sep) throws Exception {
        return DataFrame.readCsv(path, header, sep);
    }

    public static DataFrame read_csv(String path, CsvOptions options) throws Exception {
        return DataFrame.readCsv(path, options);
    }

    public static DataFrame read_csv(java.nio.file.Path path, CsvOptions options) throws Exception {
        return DataFrame.readCsv(path, options);
    }

    public static DataFrame read_csv(Reader reader, CsvOptions options) throws Exception {
        return DataFrame.readCsv(reader, options);
    }

    public static DataFrame read_csv(InputStream in, CsvOptions options) throws Exception {
        return DataFrame.readCsv(in, options);
    }

    /** pd.read_csv with parallel multi-worker parse. */
    public static DataFrame read_csv_parallel(String path, int workers) throws Exception {
        return DataFrame.readCsvParallel(path, workers);
    }

    public static DataFrame read_csv_parallel(String path) throws Exception {
        return DataFrame.readCsvParallel(path);
    }

    public static long stream_csv(String path, int workers, long maxChunkBytes,
                                  Consumer<DataFrame> consumer) throws Exception {
        return DataFrame.streamCsv(path, workers, maxChunkBytes, consumer);
    }

    public static long stream_csv(String path, Consumer<DataFrame> consumer) throws Exception {
        return DataFrame.streamCsv(path, consumer);
    }

    /** pd.read_json — alias of {@link DataFrame#readJson(String)}. */
    public static DataFrame read_json(String path) throws Exception {
        return DataFrame.readJson(path);
    }

    public static DataFrame read_json(String path, JsonOptions options) throws Exception {
        return DataFrame.readJson(path, options);
    }

    public static DataFrame read_json(java.nio.file.Path path, JsonOptions options) throws Exception {
        return DataFrame.readJson(path, options);
    }

    public static DataFrame read_json(Reader reader, JsonOptions options) throws Exception {
        return DataFrame.readJson(reader, options);
    }

    public static DataFrame read_json(InputStream in, JsonOptions options) throws Exception {
        return DataFrame.readJson(in, options);
    }

    public static DataFrame read_json_string(String json) {
        return DataFrame.readJsonString(json);
    }

    public static DataFrame read_json_string(String json, JsonOptions options) {
        return DataFrame.readJsonString(json, options);
    }

    /** pd.read_json(..., lines=True) — alias of read_jsonl. */
    public static DataFrame read_jsonl(String path) throws Exception {
        return DataFrame.readJsonl(path);
    }

    public static DataFrame read_jsonl(String path, JsonOptions options) throws Exception {
        return DataFrame.readJsonl(path, options);
    }

    public static DataFrame read_jsonl(java.nio.file.Path path, JsonOptions options) throws Exception {
        return DataFrame.readJsonl(path, options);
    }

    public static DataFrame read_jsonl(Reader reader, JsonOptions options) throws Exception {
        return DataFrame.readJsonl(reader, options);
    }

    /** pd.read_parquet — alias of {@link DataFrame#readParquet(String)}. */
    public static DataFrame read_parquet(String path) throws Exception {
        return DataFrame.readParquet(path);
    }

    public static DataFrame read_parquet(String path, int workers) throws Exception {
        return DataFrame.readParquet(path, workers);
    }

    public static DataFrame read_parquet(String path, String... columns) throws Exception {
        return DataFrame.readParquet(path, columns);
    }

    public static DataFrame read_parquet_advanced(String path,
            ParquetAdvanced.ReadOptions opts) throws Exception {
        return DataFrame.readParquetAdvanced(path, opts);
    }

    public static DataFrame read_parquet_hive(String root, String... partitionKeys) throws Exception {
        return DataFrame.readParquetHive(root, partitionKeys);
    }

    public static DataFrame read_parquet_hive(String root, String[] partitionKeys,
            ParquetAdvanced.ReadOptions opts) throws Exception {
        return DataFrame.readParquetHive(root, partitionKeys, opts);
    }

    public static long stream_parquet(String path, int batchRows,
                                      Consumer<DataFrame> consumer) throws Exception {
        return DataFrame.streamParquet(path, batchRows, consumer);
    }

    public static long stream_parquet_advanced(String path,
            ParquetAdvanced.ReadOptions opts,
            Consumer<DataFrame> consumer) throws Exception {
        return DataFrame.streamParquetAdvanced(path, opts, consumer);
    }

    /** pd.read_pickle — alias of {@link DataFrame#readPickle(String)}. */
    public static DataFrame read_pickle(String path) throws Exception {
        return DataFrame.readPickle(path);
    }

    public static DataFrame read_pickle(String path, PickleOptions options) throws Exception {
        return DataFrame.readPickle(path, options);
    }

    /** pd.read_excel — alias of {@link DataFrame#readExcel(String)}. */
    public static DataFrame read_excel(String path) throws Exception {
        return DataFrame.readExcel(path);
    }

    public static DataFrame read_excel(String path, ExcelOptions options) throws Exception {
        return DataFrame.readExcel(path, options);
    }

    public static DataFrame read_excel(InputStream in, ExcelOptions options) throws Exception {
        return DataFrame.readExcel(in, options);
    }

    public static Map<String, DataFrame> read_excel_all(String path) throws Exception {
        return DataFrame.readExcelAll(path);
    }

    public static Map<String, DataFrame> read_excel_all(String path, ExcelOptions options) throws Exception {
        return DataFrame.readExcelAll(path, options);
    }

    public static void write_excel_sheets(String path, Map<String, DataFrame> sheets) throws Exception {
        DataFrame.writeExcelSheets(path, sheets);
    }

    public static void write_excel_sheets(String path, Map<String, DataFrame> sheets,
            ExcelOptions options) throws Exception {
        DataFrame.writeExcelSheets(path, sheets, options);
    }

    /** pd.read_sql — alias of {@link DataFrame#readSql(java.sql.Connection, String)}. */
    public static DataFrame read_sql(java.sql.Connection c, String sql) throws Exception {
        return DataFrame.readSql(c, sql);
    }

    public static DataFrame read_sql(java.sql.Connection c, String sql, SqlOptions opts) throws Exception {
        return DataFrame.readSql(c, sql, opts);
    }

    public static DataFrame read_sql_table(java.sql.Connection c, String table) throws Exception {
        return DataFrame.readSqlTable(c, table);
    }

    public static DataFrame read_sql(String sqlitePath, String sql) throws Exception {
        return DataFrame.readSql(sqlitePath, sql);
    }

    public static DataFrame read_sqlite_table(String sqlitePath, String table) throws Exception {
        return DataFrame.readSqliteTable(sqlitePath, table);
    }

    public static DataFrame read_sqlite(String sqlitePath, String sql) throws Exception {
        return DataFrame.readSqlite(sqlitePath, sql);
    }

    public static DataFrame read_sqlite(String sqlitePath, String sql, SqlOptions opts) throws Exception {
        return DataFrame.readSqlite(sqlitePath, sql, opts);
    }

    public static java.sql.Connection open_sqlite(String path) throws Exception {
        return DataFrame.openSqlite(path);
    }

    public static java.sql.Connection open_sqlite_in_memory() throws Exception {
        return DataFrame.openSqliteInMemory();
    }

    /** pd.read_hdf — alias of {@link DataFrame#readHdf(String, String)}. */
    public static DataFrame read_hdf(String path, String key) throws Exception {
        return DataFrame.readHdf(path, key);
    }

    public static DataFrame read_hdf(String path, String key, Hdf5Options opts) throws Exception {
        return DataFrame.readHdf(path, key, opts);
    }

    /** pd.read_feather / read_arrow_ipc / read_arrow — alias of {@link DataFrame#readFeather(String)}. */
    public static DataFrame read_feather(String path) throws Exception {
        return DataFrame.readFeather(path);
    }

    public static DataFrame read_arrow(String path) throws Exception {
        return DataFrame.readArrow(path);
    }

    public static DataFrame read_ipc(String path) throws Exception {
        return DataFrame.readIpc(path);
    }

    /** pd.read_avro — alias of {@link DataFrame#readAvro(String)}. */
    public static DataFrame read_avro(String path) throws Exception {
        return DataFrame.readAvro(path);
    }

    public static DataFrame read_avro(String path, org.bytedeco.pytorch.data.avro.AvroOptions opts) throws Exception {
        return DataFrame.readAvro(path, opts);
    }

    /** pd.read_orc — alias of {@link DataFrame#readOrc(String)}. */
    public static DataFrame read_orc(String path) throws Exception {
        return DataFrame.readOrc(path);
    }

    public static DataFrame read_orc(String path, org.bytedeco.pytorch.data.orc.OrcOptions opts) throws Exception {
        return DataFrame.readOrc(path, opts);
    }

    public static DataFrame read_orc_format(String path) throws Exception {
        return DataFrame.readOrcFormat(path);
    }

    public static DataFrame read_orc_format(String path,
            org.bytedeco.pytorch.data.orc.OrcOptions opts) throws Exception {
        return DataFrame.readOrcFormat(path, opts);
    }

    // =====================================================================
    // 3. NumPy / Torch interop
    // =====================================================================

    /** pd.DataFrame.values (numpy) — read a numpy .npy file. */
    public static DataFrame read_numpy(String path) throws Exception {
        return DataFrame.readNpy(path);
    }

    public static DataFrame read_numpy(String path, Map<String, Column.DType> schema) throws Exception {
        return DataFrame.readNpy(path, schema);
    }

    /** pd.DataFrame.values (numpy) — read a .npz archive. */
    public static DataFrame read_npz(String path) throws Exception {
        return DataFrame.readNpz(path);
    }

    public static DataFrame read_npz(String path, String key) throws Exception {
        return DataFrame.readNpz(path, key);
    }

    /** pd.from_records / pd.DataFrame(tensor) — alias of {@link DataFrame#fromTensor(Tensor, String...)}. */
    public static DataFrame from_tensor(Tensor t, String... colNames) {
        return DataFrame.fromTensor(t, colNames);
    }

    public static DataFrame from_tensor(Tensor t, DataFrame.TensorLayout layout, String... colNames) {
        return DataFrame.fromTensor(t, layout, colNames);
    }

    public static DataFrame from_tensor_rows(Tensor t, String colName) {
        return DataFrame.fromTensorRows(t, colName);
    }

    public static DataFrame from_tensors(Map<String, Tensor> tensors) {
        return DataFrame.fromTensors(tensors);
    }

    public static DataFrame from_tensor_data(String colName, TensorData... cells) {
        return DataFrame.fromTensorData(colName, cells);
    }

    public static DataFrame from_ndarray(org.bytedeco.pytorch.data.numpy.NDArray arr) {
        return DataFrame.fromNDArray(arr);
    }

    public static DataFrame from_ndarray(org.bytedeco.pytorch.data.numpy.NDArray arr,
            DataFrame.TensorLayout layout) {
        return DataFrame.fromNDArray(arr, layout);
    }

    public static DataFrame from_records(List<Map<String, Object>> records) {
        return DataFrame.fromRecords(records);
    }

    /** PT checkpoint → DataFrame (torch.load style). */
    public static DataFrame read_pt(String path) throws Exception {
        return DataFrame.readPT(path);
    }

    public static DataFrame read_pt(String path, DataFrame.PTTODataFrameOptions opts) throws Exception {
        return DataFrame.readPT(path, opts);
    }

    /** SafeTensors → DataFrame. */
    public static DataFrame read_safetensors(String path) throws Exception {
        return DataFrame.readSafetensors(path);
    }

    /** GGUF metadata/tensors → DataFrame. */
    public static DataFrame read_gguf(String path) throws Exception {
        return DataFrame.readGguf(path);
    }

    /** Multimodal loaders (Daft-style). */
    public static DataFrame read_images(String pathOrGlob) throws Exception {
        return DataFrame.readImages(pathOrGlob);
    }

    public static DataFrame read_images(String pathOrGlob, MediaBridge.ImageOptions opts) throws Exception {
        return DataFrame.readImages(pathOrGlob, opts);
    }

    public static DataFrame read_audio(String pathOrGlob) throws Exception {
        return DataFrame.readAudio(pathOrGlob);
    }

    public static DataFrame read_audio(String pathOrGlob, int sampleRate, boolean mono) throws Exception {
        return DataFrame.readAudio(pathOrGlob, sampleRate, mono);
    }

    public static DataFrame read_audio(String pathOrGlob, MediaBridge.AudioOptions opts) throws Exception {
        return DataFrame.readAudio(pathOrGlob, opts);
    }

    public static DataFrame read_video(String pathOrGlob) throws Exception {
        return DataFrame.readVideo(pathOrGlob);
    }

    public static DataFrame read_video(String pathOrGlob, MediaBridge.VideoOptions opts) throws Exception {
        return DataFrame.readVideo(pathOrGlob, opts);
    }

    public static DataFrame read_image_folder(String root) throws Exception {
        return DataFrame.readImageFolder(root);
    }

    public static DataFrame read_audio_folder(String root) throws Exception {
        return DataFrame.readAudioFolder(root);
    }

    public static DataFrame read_text_folder(String root) throws Exception {
        return DataFrame.readTextFolder(root);
    }

    public static DataFrame read_multimodal(String pathOrDir) throws Exception {
        return DataFrame.readMultimodal(pathOrDir);
    }

    public static DataFrame from_images(String imageCol, List<ImageData> images) {
        return DataFrame.fromImages(imageCol, images);
    }

    public static DataFrame from_opencv(String imageCol, List<org.bytedeco.pytorch.Tensor> tensors) {
        return DataFrame.fromOpenCV(imageCol, tensors);
    }

    public static DataFrame from_ffmpeg_frames(List<org.bytedeco.pytorch.Tensor> frames, double fps) {
        return DataFrame.fromFFmpegFrames(frames, fps);
    }

    public static DataFrame from_audio_tensors(List<org.bytedeco.pytorch.Tensor> waves, int sampleRate) {
        return DataFrame.fromAudioTensors(waves, sampleRate);
    }

    public static DataFrame from_embeddings(String embCol, float[][] vectors, String modelName) {
        return DataFrame.fromEmbeddings(embCol, vectors, modelName);
    }

    public static DataFrame from_vectors(String vectorCol, float[][] data) {
        return DataFrame.fromVectors(vectorCol, data);
    }

    public static DataFrame from_vectors(String vectorCol, float[][] data, String idCol, long[] ids) {
        return DataFrame.fromVectors(vectorCol, data, idCol, ids);
    }

    // =====================================================================
    // 4. Arrow IPC / Lance / DuckDB
    // =====================================================================

    /** pd.read_lance — alias of {@link DataFrame#readLance(String)}. */
    public static DataFrame read_lance(String path) throws Exception {
        return DataFrame.readLance(path);
    }

    public static DataFrame read_lance(String path,
            org.bytedeco.pytorch.utils.lance.LanceReadOptions opts) throws Exception {
        return DataFrame.readLance(path, opts);
    }

    public static DataFrame read_lance_training(String path) throws Exception {
        return DataFrame.readLanceTraining(path);
    }

    public static org.bytedeco.pytorch.utils.lance.Lance open_lance(String path) throws Exception {
        return DataFrame.openLance(path);
    }

    public static LanceDataset open_lance_training(String path) throws Exception {
        return DataFrame.openLanceTraining(path);
    }

    /** pd.read_duckdb / scan_duckdb — alias of {@link DataFrame#readDuckDB(String)}. */
    public static DataFrame read_duckdb(String path) throws Exception {
        return DataFrame.readDuckDB(path);
    }

    public static DataFrame read_duckdb_parquet(String path) throws Exception {
        return DataFrame.readDuckDBParquet(path);
    }

    public static DataFrame read_duckdb_csv(String path) throws Exception {
        return DataFrame.readDuckDBCsv(path);
    }

    public static DataFrame read_duckdb_json(String path) throws Exception {
        return DataFrame.readDuckDBJson(path);
    }

    public static DataFrame read_duckdb_orc(String path) throws Exception {
        return DataFrame.readDuckDBOrc(path);
    }

    public static DataFrame read_duckdb_sql(String sql) throws Exception {
        return DataFrame.readDuckDBSql(sql);
    }

    public static DataFrame read_duckdb(java.nio.file.Path dbFile, String tableOrSql) throws Exception {
        return DataFrame.readDuckDB(dbFile, tableOrSql);
    }

    public static DataFrame read_duckdb_table(String dbPath, String table) throws Exception {
        return DataFrame.readDuckDBTable(dbPath, table);
    }

    public static org.bytedeco.pytorch.utils.duckdb.DuckDB open_duckdb() throws Exception {
        return DataFrame.openDuckDB();
    }

    public static org.bytedeco.pytorch.utils.duckdb.DuckDB open_duckdb(String dbPath) throws Exception {
        return DataFrame.openDuckDB(dbPath);
    }

    public static org.bytedeco.pytorch.utils.duckdb.DuckDB open_duckdb(java.nio.file.Path dbFile) throws Exception {
        return DataFrame.openDuckDB(dbFile);
    }

    // =====================================================================
    // 5. JDBC / ORM
    // =====================================================================

    public static DataFrame read_mysql(String jdbcUrl, String sql, String user, String password) throws Exception {
        return DataFrame.readMySQL(jdbcUrl, sql, user, password);
    }

    public static DataFrame read_jdbc_to_dataframe(String jdbcUrl, String user, String password,
            String database, String table, int limit) throws Exception {
        return DataFrame.queryJdbcToDataFrame(jdbcUrl, user, password, database, table, limit);
    }

    public static DataFrame read_jdbc_to_dataframe(String jdbcUrl, String database, String table,
            int limit) throws Exception {
        return DataFrame.queryJdbcToDataFrame(jdbcUrl, database, table, limit);
    }

    public static <T> List<T> orm_query(String jdbcUrl, String user, String password,
            String database, String table, int limit, Class<T> beanType) throws Exception {
        return DataFrame.ormQuery(jdbcUrl, user, password, database, table, limit, beanType);
    }

    public static <T> List<T> orm_query(String jdbcUrl, String database, String table,
            int limit, Class<T> beanType) throws Exception {
        return DataFrame.ormQuery(jdbcUrl, database, table, limit, beanType);
    }

    // =====================================================================
    // 6. Doris / Iceberg / Hudi / Paimon / Gravitino
    // =====================================================================

    public static DataFrame read_doris(org.bytedeco.pytorch.utils.doris.DorisOptions opts) throws Exception {
        return DataFrame.readDoris(opts);
    }

    public static DataFrame query_doris(org.bytedeco.pytorch.utils.doris.DorisOptions opts,
            String sql) throws Exception {
        return DataFrame.queryDoris(opts, sql);
    }

    public static DataFrame read_iceberg(org.bytedeco.pytorch.utils.iceberg.IcebergOptions opts) throws Exception {
        return DataFrame.readIceberg(opts);
    }

    public static DataFrame read_hudi(org.bytedeco.pytorch.utils.hudi.HudiOptions opts) throws Exception {
        return DataFrame.readHudi(opts);
    }

    public static DataFrame read_paimon(org.bytedeco.pytorch.utils.paimon.PaimonOptions opts) throws Exception {
        return DataFrame.readPaimon(opts);
    }

    public static DataFrame read_gravitino(org.bytedeco.pytorch.utils.gravitino.GravitinoOptions opts) throws Exception {
        return DataFrame.readGravitino(opts);
    }

    public static DataFrame read_minio(org.bytedeco.pytorch.utils.minio.Minio client,
            org.bytedeco.pytorch.utils.minio.MinioOptions opts) {
        return DataFrame.readMinio(client, opts);
    }

    public static DataFrame read_minio(String uri, org.bytedeco.pytorch.utils.minio.MinioOptions opts) {
        return DataFrame.readMinio(uri, opts);
    }

    // =====================================================================
    // 7. Redis / Kafka / streaming
    // =====================================================================

    public static Redis open_redis() {
        return DataFrame.openRedis();
    }

    public static Redis open_redis(String host, int port) {
        return DataFrame.openRedis(host, port);
    }

    public static Redis open_redis(String host, int port, String password) {
        return DataFrame.openRedis(host, port, password);
    }

    public static Redis open_redis_uri(String uri) {
        return DataFrame.openRedis(uri);
    }

    public static DataFrame read_redis(Redis redis, RedisOptions opts) throws Exception {
        return DataFrame.readRedis(redis, opts);
    }

    public static DataFrame read_redis(Redis redis, String prefix) throws Exception {
        return DataFrame.readRedis(redis, prefix);
    }

    public static DataFrame read_redis_hash(Redis redis, String prefix) {
        return DataFrame.readRedisHash(redis, prefix);
    }

    public static DataFrame read_redis_json(Redis redis, String prefix) {
        return DataFrame.readRedisJson(redis, prefix);
    }

    public static DataFrame read_redis_frame(Redis redis, String key) {
        return DataFrame.readRedisFrame(redis, key);
    }

    public static DataFrame read_redis(String redisUri, RedisOptions opts) throws Exception {
        return DataFrame.readRedis(redisUri, opts);
    }

    public static DataFrame read_redis(String redisUri, String prefix) throws Exception {
        return DataFrame.readRedis(redisUri, prefix);
    }

    public static DataFrame read_redis_keys(Redis redis, java.util.Collection<String> keys) {
        return DataFrame.readRedisKeys(redis, keys);
    }

    /** Convenience: scan keys matching {@code pattern} up to {@code limit} and read. */
    public static DataFrame read_redis_keys(Redis redis, String pattern, int limit) throws Exception {
        java.util.List<String> keys = new java.util.ArrayList<>();
        try {
            java.util.List<String> all = redis.keys(pattern);
            if (all != null) {
                int n = Math.min(limit > 0 ? limit : all.size(), all.size());
                for (int i = 0; i < n; i++) keys.add(all.get(i));
            }
        } catch (Exception ignored) {}
        return DataFrame.readRedisKeys(redis, keys);
    }

    public static Kafka open_kafka(String bootstrapServers) {
        return DataFrame.openKafka(bootstrapServers);
    }

    public static Kafka open_kafka(KafkaOptions options) {
        return DataFrame.openKafka(options);
    }

    public static Kafka open_kafka_uri(String uri) {
        return DataFrame.openKafkaUri(uri);
    }

    public static DataFrame read_kafka(Kafka kafka, KafkaOptions options) {
        return DataFrame.readKafka(kafka, options);
    }

    public static DataFrame read_kafka(Kafka kafka) {
        return DataFrame.readKafka(kafka);
    }

    public static DataFrame read_kafka(String bootstrapServers, String topic, String groupId) {
        return DataFrame.readKafka(bootstrapServers, topic, groupId);
    }

    public static DataFrame read_kafka(String bootstrapServers, String topic,
            String groupId, KafkaOptions options) {
        return DataFrame.readKafka(bootstrapServers, topic, groupId);
    }

    public static long stream_kafka(Kafka kafka, KafkaOptions options, int batchRows,
            Consumer<DataFrame> consumer) {
        return DataFrame.streamKafka(kafka, options, batchRows, consumer);
    }

    public static long stream_kafka(KafkaOptions options, int batchRows,
            Consumer<DataFrame> consumer) {
        return DataFrame.streamKafka(options, batchRows, consumer);
    }

    public static long stream_kafka(String bootstrapServers, String topic, String groupId,
            int batchRows, Consumer<DataFrame> consumer) {
        return DataFrame.streamKafka(bootstrapServers, topic, groupId, batchRows, consumer);
    }

    public static DataFrame read_kafka_file(String path) {
        return DataFrame.readKafkaFile(path);
    }

    public static DataFrame read_kafka_jsonl(String path) {
        return DataFrame.readKafkaJsonl(path);
    }

    // =====================================================================
    // 8. Vector stores / search
    // =====================================================================

    public static VectorStore open_vector_store(String uri) {
        return DataFrame.openVectorStore(uri);
    }

    public static VectorStore open_vector_store(String scheme, Map<String, Object> config) {
        return DataFrame.openVectorStore(scheme, config);
    }

    public static DataFrame read_vector_store(String scheme, Map<String, Object> config) throws Exception {
        return DataFrame.readVectorStore(scheme, config);
    }

    public static DataFrame read_vector_store(String scheme, Map<String, Object> config, int limit) throws Exception {
        return DataFrame.readVectorStore(scheme, config, limit);
    }

    public static DataFrame read_vector_store(String uri) throws Exception {
        return DataFrame.readVectorStore(uri);
    }

    public static DataFrame read_vector_store(String uri, int limit) throws Exception {
        return DataFrame.readVectorStore(uri, limit);
    }

    public static DataFrame search_vector_store(String uri, float[] query, int topK) throws Exception {
        return DataFrame.searchVectorStore(uri, query, topK);
    }

    public static DataFrame read_milvus(Milvus milvus, MilvusOptions options) {
        return DataFrame.readMilvus(milvus, options);
    }

    public static DataFrame read_milvus(Milvus milvus, String collection) {
        return DataFrame.readMilvus(milvus, collection);
    }

    public static DataFrame read_milvus(String milvusUri, MilvusOptions options) {
        return DataFrame.readMilvus(milvusUri, options);
    }

    public static DataFrame search_milvus(Milvus milvus,
            float[] query, int topK, MilvusOptions options) {
        return DataFrame.searchMilvus(milvus, query, topK, options);
    }

    /** Convenience: search a Milvus collection by name. */
    public static DataFrame search_milvus(Milvus milvus, String collection,
            float[] query, int topK) {
        return DataFrame.searchMilvus(milvus, query, topK,
                MilvusOptions.collection(collection));
    }

    public static DataFrame read_opensearch(OpenSearch client, OpenSearchOptions options) {
        return DataFrame.readOpenSearch(client, options);
    }

    public static DataFrame read_opensearch(OpenSearch client, String index) {
        return DataFrame.readOpenSearch(client, index);
    }

    public static DataFrame read_opensearch(String openSearchUri, OpenSearchOptions options) {
        return DataFrame.readOpenSearch(openSearchUri, options);
    }

    public static DataFrame search_opensearch(OpenSearch client,
            float[] query, int topK, OpenSearchOptions options) {
        return DataFrame.searchOpenSearch(client, query, topK, options);
    }

    public static DataFrame search_opensearch(OpenSearch client, String index,
            float[] query, int topK) {
        return DataFrame.searchOpenSearch(client, query, topK,
                OpenSearchOptions.index(index));
    }

    public static DataFrame read_mongo(Mongo mongo, MongoOptions options) {
        return DataFrame.readMongo(mongo, options);
    }

    public static DataFrame read_mongo(Mongo mongo, String database, String collection) {
        return DataFrame.readMongo(mongo, database, collection);
    }

    public static DataFrame read_mongo(String mongoUri, MongoOptions options) {
        return DataFrame.readMongo(mongoUri, options);
    }

    public static DataFrame search_mongo(Mongo mongo,
            float[] query, int topK, MongoOptions options) {
        return DataFrame.searchMongo(mongo, query, topK, options);
    }

    public static DataFrame search_mongo(Mongo mongo, String database, String collection,
            float[] query, int topK) {
        return DataFrame.searchMongo(mongo, query, topK,
                MongoOptions.collection(database, collection));
    }

    public static DataFrame read_pgvector(PgVector pg, PgVectorOptions options) {
        return DataFrame.readPgVector(pg, options);
    }

    public static DataFrame read_pgvector(PgVector pg, String table) {
        return DataFrame.readPgVector(pg, table);
    }

    public static DataFrame read_pgvector(String jdbcUri, PgVectorOptions options) {
        return DataFrame.readPgVector(jdbcUri, options);
    }

    public static DataFrame search_pgvector(PgVector pg,
            float[] query, int topK, PgVectorOptions options) {
        return DataFrame.searchPgVector(pg, query, topK, options);
    }

    public static DataFrame search_pgvector(PgVector pg, String table,
            float[] query, int topK) {
        return DataFrame.searchPgVector(pg, query, topK,
                PgVectorOptions.table(table));
    }

    public static DataFrame vector_search(VectorStore store, float[] query, int topK) {
        return DataFrame.vectorSearch(store, query, topK);
    }

    public static DataFrame from_vector_store(VectorStore store) {
        return DataFrame.fromVectorStore(store);
    }

    public static DataFrame from_vector_store(VectorStore store, int limit) {
        return DataFrame.fromVectorStore(store, limit);
    }

    public static DataFrame from_vector_store(VectorStore store, int offset, int limit) {
        DataFrame base = DataFrame.fromVectorStore(store, limit);
        return base.iloc(offset, base.rowCount());
    }

    public static DataFrame from_vector_search(VectorStore store, float[] query, int topK) {
        return DataFrame.fromVectorSearch(store, query, topK);
    }

    // =====================================================================
    // 9. Auto-detect read + schema inference
    // =====================================================================

    /** pd.read — extension-aware loader (csv/parquet/json/orc/avro/pickle/npy/npz/...). */
    public static DataFrame read(String path) throws Exception {
        return DataFrame.read(path);
    }

    public static Schema infer_schema(String path) throws Exception {
        return DataFrame.inferSchema(path);
    }

    public static void print_schema(String path) throws Exception {
        DataFrame.printSchema(path);
    }

    // =====================================================================
    // 10. Combined / reshape operations
    // =====================================================================

    /** pd.concat — alias of {@link DataFrame#concat(List, int)}. */
    public static DataFrame concat(List<DataFrame> dfs, int axis) throws Exception {
        return DataFrame.concat(dfs, axis);
    }

    public static DataFrame concat(DataFrame... frames) throws Exception {
        return DataFrame.concat(Arrays.asList(frames), 0);
    }

    public static DataFrame concat(List<DataFrame> dfs) throws Exception {
        return DataFrame.concat(dfs, 0);
    }

    /** pd.concat([df1, df2], axis=1) — column-wise concat. */
    public static DataFrame concat_cols(DataFrame... frames) throws Exception {
        return DataFrame.concat(Arrays.asList(frames), 1);
    }

    /** pd.concat([df1, df2], axis=0) — row-wise concat. */
    public static DataFrame concat_rows(DataFrame... frames) throws Exception {
        return DataFrame.concat(Arrays.asList(frames), 0);
    }

    public static DataFrame hstack(DataFrame... frames) throws Exception {
        return DataFrame.hstack(frames);
    }

    public static DataFrame hstack(List<DataFrame> frames) throws Exception {
        return DataFrame.hstack(frames);
    }

    public static DataFrame vstack(DataFrame... frames) throws Exception {
        return DataFrame.vstack(frames);
    }

    public static DataFrame vstack(List<DataFrame> frames) throws Exception {
        return DataFrame.vstack(frames);
    }

    /** pd.merge — left+right on column. */
    public static DataFrame merge(DataFrame left, DataFrame right, String leftOn, String rightOn,
            String how) throws Exception {
        return left.merge(right, leftOn, rightOn, how);
    }

    public static DataFrame merge(DataFrame left, DataFrame right, String on) throws Exception {
        return left.merge(right, on, on, "inner");
    }

    public static DataFrame merge(DataFrame left, DataFrame right, String on, String how) throws Exception {
        return left.merge(right, on, on, how);
    }

    /** pd.merge_asof — alias of {@link DataFrame#mergeAsof(DataFrame, DataFrame, String)}. */
    public static DataFrame merge_asof(DataFrame left, DataFrame right, String on) throws Exception {
        return DataFrame.mergeAsof(left, right, on);
    }

    /** Full merge_asof with tolerance + direction. */
    public static DataFrame merge_asof(DataFrame left, DataFrame right,
            String leftOn, String rightOn, String direction, Double tolerance) throws Exception {
        return DataFrame.mergeAsof(left, right, leftOn, rightOn, direction, tolerance);
    }

    /** Full merge_asof with all options. */
    public static DataFrame merge_asof(DataFrame left, DataFrame right,
            String leftOn, String rightOn, String direction, Double tolerance,
            String[] by, boolean allowExactMatches) throws Exception {
        return DataFrame.mergeAsof(left, right, leftOn, rightOn, direction, tolerance, by, allowExactMatches);
    }

    /** pd.crosstab — alias of {@link DataFrame#crosstab(DataFrame, String, String)}. */
    public static DataFrame crosstab(DataFrame df, String indexCol, String columnsCol) {
        return DataFrame.crosstab(df, indexCol, columnsCol);
    }

    public static DataFrame crosstab(DataFrame df, String indexCol, String columnsCol,
            String valuesCol, String aggFunc) {
        return DataFrame.crosstab(df, indexCol, columnsCol, valuesCol, aggFunc);
    }

    public static DataFrame join(DataFrame left, DataFrame right, String on) throws Exception {
        return left.join(right, on, "inner");
    }

    public static DataFrame join(DataFrame left, DataFrame right, String on, String how) throws Exception {
        return left.join(right, on, how);
    }

    // =====================================================================
    // 11. Builders / Series-like constructors
    // =====================================================================

    /**
     * pd.Series → single-column DataFrame.
     * The data type is inferred from the first non-null element.
     */
    public static DataFrame Series(String name, List<?> values) {
        DataFrame df = DataFrame.create();
        Column.DType dtype = Column.DType.STRING;
        if (values != null && !values.isEmpty()) {
            for (Object v : values) {
                if (v != null) { dtype = inferDType(v); break; }
            }
        }
        df.addColumn(name, dtype);
        if (values != null) {
            for (Object v : values) {
                int ri = df.addRow();
                df.set(ri, name, v);
            }
        }
        return df;
    }

    public static DataFrame Series(List<?> values) {
        return Series("0", values);
    }

    /** pd.Series of doubles. */
    public static DataFrame Series(String name, double[] values) {
        List<Double> list = new ArrayList<>(values.length);
        for (double v : values) list.add(v);
        return Series(name, list);
    }

    /** pd.Series of longs. */
    public static DataFrame Series(String name, long[] values) {
        List<Long> list = new ArrayList<>(values.length);
        for (long v : values) list.add(v);
        return Series(name, list);
    }

    /** pd.Series of ints. */
    public static DataFrame Series(String name, int[] values) {
        List<Integer> list = new ArrayList<>(values.length);
        for (int v : values) list.add(v);
        return Series(name, list);
    }

    /** pd.Series with an index column attached (mirrors pandas Series(name, data, index)). */
    public static DataFrame Series(String name, List<?> values, List<?> index) {
        DataFrame df = Series(name, values);
        if (index != null) {
            Column idx = new Column("index", Column.DType.STRING);
            for (Object i : index) idx.add(i == null ? null : i.toString());
            df.columns().add(0, idx); // best-effort; full insert handled by addColumn flow
            try {
                df.addColumn(idx.copy());
            } catch (Exception ignored) {}
        }
        return df;
    }

    // =====================================================================
    // 12. Time / date helpers (pd.date_range, pd.Timestamp, pd.Timedelta)
    // =====================================================================

    /**
     * pd.date_range — generate a DatetimeIndex as a single-column DataFrame.
     *
     * <pre>
     *   Pandas.date_range("2024-01-01", "2024-01-10", "D");
     *   Pandas.date_range("2024-01-01", periods=24, freq="H");
     * </pre>
     *
     * @param start inclusive start
     * @param end   inclusive end (periods takes precedence when &gt; 0)
     * @param freq  pandas-style frequency token: "D","H","T"/"min","S","L"/"ms",
     *              "U"/"us","N","W","M","Y" or a {@link ChronoUnit} name
     */
    public static DataFrame date_range(String start, String end, String freq) {
        return date_range(start, end, -1, freq, ZoneId.of("UTC"));
    }

    public static DataFrame date_range(String start, String end, String freq, ZoneId zone) {
        return date_range(start, end, -1, freq, zone);
    }

    public static DataFrame date_range(String start, int periods, String freq) {
        return date_range(start, null, periods, freq, ZoneId.of("UTC"));
    }

    public static DataFrame date_range(String start, int periods, String freq, ZoneId zone) {
        return date_range(start, null, periods, freq, zone);
    }

    public static DataFrame date_range(String start, String end, int periods, String freq) {
        return date_range(start, end, periods, freq, ZoneId.of("UTC"));
    }

    public static DataFrame date_range(String start, String end, int periods,
            String freq, ZoneId zone) {
        ZoneId z = zone == null ? ZoneId.of("UTC") : zone;
        ChronoUnit unit = parseFreq(freq);
        Instant cur = Instant.parse(fixIso(start));
        Instant stop = end == null ? null : Instant.parse(fixIso(end));

        DataFrame df = DataFrame.create();
        df.addColumn("date", Column.DType.DATETIME);

        if (periods <= 0) {
            while (stop == null || !cur.isAfter(stop)) {
                int ri = df.addRow();
                df.set(ri, "date", java.time.ZonedDateTime.ofInstant(cur, z));
                cur = cur.plus(1, unit);
            }
        } else {
            for (int i = 0; i < periods; i++) {
                int ri = df.addRow();
                df.set(ri, "date", java.time.ZonedDateTime.ofInstant(cur, z));
                cur = cur.plus(1, unit);
            }
        }
        return df;
    }

    /** pd.date_range(periods=…) shorthand. */
    public static DataFrame date_range_periods(String start, int periods, String freq) {
        return date_range(start, null, periods, freq);
    }

    /** pd.period_range — same shape as date_range but stored as ISO string (period). */
    public static DataFrame period_range(String start, int periods, String freq) {
        ChronoUnit unit = parseFreq(freq);
        LocalDateTime cur = LocalDateTime.parse(fixIso(start).substring(0,
                Math.min(19, fixIso(start).length())).replace('T', ' '));
        DataFrame df = DataFrame.create();
        df.addColumn("period", Column.DType.STRING);
        DateTimeFormatter fmt = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");
        for (int i = 0; i < periods; i++) {
            int ri = df.addRow();
            Object v = switch (unit) {
                case DAYS, HALF_DAYS -> cur.toLocalDate().atStartOfDay();
                case HOURS -> cur;
                case MINUTES -> cur;
                case SECONDS -> cur;
                case MILLIS -> cur;
                case MICROS -> cur;
                case NANOS -> cur;
                case MONTHS -> cur.withDayOfMonth(1);
                case YEARS -> cur.withDayOfYear(1);
                default -> cur;
            };
            df.set(ri, "period", v.toString());
            cur = cur.plus(1, unit);
        }
        return df;
    }

    /** pd.bdate_range — business-day frequency. */
    public static DataFrame bdate_range(String start, String end) {
        LocalDate s = LocalDate.parse(start.length() > 10 ? start.substring(0, 10) : start);
        LocalDate e = LocalDate.parse(end.length() > 10 ? end.substring(0, 10) : end);
        DataFrame df = DataFrame.create();
        df.addColumn("date", Column.DType.DATETIME);
        for (LocalDate d = s; !d.isAfter(e); d = d.plusDays(1)) {
            DayOfWeek dw = d.getDayOfWeek();
            if (dw != DayOfWeek.SATURDAY && dw != DayOfWeek.SUNDAY) {
                int ri = df.addRow();
                df.set(ri, "date", d.atStartOfDay(ZoneId.of("UTC")));
            }
        }
        return df;
    }

    public static DataFrame bdate_range(String start, int periods) {
        LocalDate s = LocalDate.parse(start.length() > 10 ? start.substring(0, 10) : start);
        DataFrame df = DataFrame.create();
        df.addColumn("date", Column.DType.DATETIME);
        LocalDate d = s;
        int added = 0;
        while (added < periods) {
            DayOfWeek dw = d.getDayOfWeek();
            if (dw != DayOfWeek.SATURDAY && dw != DayOfWeek.SUNDAY) {
                int ri = df.addRow();
                df.set(ri, "date", d.atStartOfDay(ZoneId.of("UTC")));
                added++;
            }
            d = d.plusDays(1);
        }
        return df;
    }

    /**
     * pd.Timestamp(value) — parse ISO-8601 / common patterns into a ZonedDateTime
     * that fits the {@link Column.DType#DATE} cells.
     */
    public static Object Timestamp(String value) {
        if (value == null) return null;
        String v = value.trim();
        try {
            if (v.length() == 10) return LocalDate.parse(v).atStartOfDay(ZoneId.of("UTC"));
            if (v.length() == 19) return LocalDateTime.parse(v).atZone(ZoneId.of("UTC"));
            if (v.length() == 25 && v.charAt(10) == 'T')
                return LocalDateTime.parse(v.substring(0, 19)).atZone(ZoneId.of("UTC"));
            return Instant.parse(v).atZone(ZoneId.of("UTC"));
        } catch (Exception ex) {
            throw new IllegalArgumentException("Cannot parse timestamp: " + value, ex);
        }
    }

    public static Object Timestamp(LocalDate d) {
        return d.atStartOfDay(ZoneId.of("UTC"));
    }

    public static Object Timestamp(LocalDateTime dt) {
        return dt.atZone(ZoneId.of("UTC"));
    }

    public static Object Timestamp(Instant i) {
        return i.atZone(ZoneId.of("UTC"));
    }

    public static long Timedelta(String value) {
        if (value == null) return 0L;
        String v = value.trim().toLowerCase();
        try {
            if (v.endsWith("ms")) return Long.parseLong(v.substring(0, v.length() - 2));
            if (v.endsWith("s")) return Long.parseLong(v.substring(0, v.length() - 1)) * 1000L;
            if (v.endsWith("m") || v.endsWith("min"))
                return Long.parseLong(v.substring(0, v.length() - (v.endsWith("min") ? 3 : 1))) * 60_000L;
            if (v.endsWith("h")) return Long.parseLong(v.substring(0, v.length() - 1)) * 3_600_000L;
            if (v.endsWith("d")) return Long.parseLong(v.substring(0, v.length() - 1)) * 86_400_000L;
            return Long.parseLong(v);
        } catch (NumberFormatException ex) {
            return Duration.parse(v.toUpperCase().startsWith("PT") ? v.toUpperCase() : "PT" + v.toUpperCase())
                    .toMillis();
        }
    }

    /** pd.to_datetime — best-effort conversion of a column to TIMESTAMP dtype. */
    public static DataFrame to_datetime(DataFrame df, String columnName) {
        Column col = df.column(columnName);
        List<Object> out = new ArrayList<>(col.size());
        for (int i = 0; i < col.size(); i++) {
            Object v = col.get(i);
            if (v == null) out.add(null);
            else if (v instanceof Number) out.add(((Number) v).longValue());
            else out.add(Timestamp(v.toString()));
        }
        DataFrame result = df.copy();
        for (int i = 0; i < result.rowCount(); i++) {
            result.set(i, columnName, out.get(i));
        }
        // Force dtype to TIMESTAMP by renaming/recreating if necessary
        result.renameColumn(columnName, columnName);
        return result;
    }

    // =====================================================================
    // 13. Random / synthetic data (pd.util.testing.*)
    // =====================================================================

    /** pd.util.testing.makeDataFrame — random numeric frame. */
    public static DataFrame make_dataframe(int rows, int cols, long seed) {
        Random rng = new Random(seed);
        DataFrame df = DataFrame.create();
        for (int c = 0; c < cols; c++) {
            df.addColumn("C" + c, Column.DType.FLOAT64);
            for (int r = 0; r < rows; r++) df.addCell(r, "C" + c, rng.nextGaussian());
        }
        return df;
    }

    public static DataFrame make_dataframe(int rows, int cols) {
        return make_dataframe(rows, cols, 42L);
    }

    /** pd.util.testing.makeMixedDataFrame — mixed types for docstring examples. */
    public static DataFrame make_mixed_dataframe() {
        DataFrame df = DataFrame.create();
        df.addColumn("A", Column.DType.FLOAT64);
        df.addColumn("B", Column.DType.INT64);
        df.addColumn("C", Column.DType.STRING);
        df.addColumn("D", Column.DType.BOOLEAN);
        Object[][] rows = new Object[][]{
            {1.0, 1L, "foo", true},
            {2.0, 2L, "bar", false},
            {3.0, 3L, "baz", false},
            {4.0, 4L, "foo", true},
            {5.0, 5L, "bar", false}
        };
        for (Object[] row : rows) {
            int ri = df.addRow();
            df.set(ri, "A", row[0]);
            df.set(ri, "B", row[1]);
            df.set(ri, "C", row[2]);
            df.set(ri, "D", row[3]);
        }
        return df;
    }

    /** pd.util.testing.makeTimeDataFrame — mixed numeric/time columns. */
    public static DataFrame make_time_dataframe(int n) {
        DataFrame df = date_range("2020-01-01", n, "D");
        df.addColumn("A", Column.DType.FLOAT64);
        df.addColumn("B", Column.DType.FLOAT64);
        df.addColumn("C", Column.DType.FLOAT64);
        for (int i = 0; i < n; i++) {
            df.set(i, "A", Math.sin(i));
            df.set(i, "B", Math.cos(i));
            df.set(i, "C", i + 1);
        }
        return df;
    }

    /** pd.util.testing.makeMissingDataframe — half NaN cells. */
    public static DataFrame make_missing_dataframe() {
        DataFrame df = DataFrame.create();
        df.addColumn("A", Column.DType.FLOAT64);
        df.addColumn("B", Column.DType.FLOAT64);
        df.addColumn("C", Column.DType.FLOAT64);
        for (int i = 0; i < 30; i++) {
            int ri = df.addRow();
            df.set(ri, "A", i % 2 == 0 ? null : (double) i);
            df.set(ri, "B", i % 3 == 0 ? null : (double) i);
            df.set(ri, "C", i % 5 == 0 ? null : (double) i);
        }
        return df;
    }

    /** pd.util.testing.makeCustomIndex — datetime index frame. */
    public static DataFrame make_periodic_frame(String freq, int n) {
        DataFrame df = date_range("2020-01-01", n, freq);
        df.addColumn("value", Column.DType.FLOAT64);
        Random rng = new Random(7);
        for (int i = 0; i < n; i++) df.set(i, "value", rng.nextDouble());
        return df;
    }

    // =====================================================================
    // 14. Conversion / utility
    // =====================================================================

    /** pd.factorize — return unique integer codes + unique values. */
    public static FactorizeResult factorize(List<?> values) {
        if (values == null) values = Collections.emptyList();
        Map<Object, Integer> codeMap = new LinkedHashMap<>();
        List<Object> uniques = new ArrayList<>();
        int[] codes = new int[values.size()];
        for (int i = 0; i < values.size(); i++) {
            Object v = values.get(i);
            Integer idx = codeMap.get(v);
            if (idx == null) {
                idx = uniques.size();
                uniques.add(v);
                codeMap.put(v, idx);
            }
            codes[i] = idx;
        }
        FactorizeResult r = new FactorizeResult();
        r.codes = codes;
        r.uniques = uniques;
        return r;
    }

    /** pd.get_dummies — one-hot encode a string column. */
    public static DataFrame get_dummies(DataFrame df, String columnName) {
        Column col = df.column(columnName);
        LinkedHashSet<String> uniques = new LinkedHashSet<>();
        for (int i = 0; i < col.size(); i++) {
            Object v = col.get(i);
            uniques.add(v == null ? "null" : v.toString());
        }
        DataFrame result = df.copy();
        for (String u : uniques) {
            Column oc = new Column(columnName + "_" + u, Column.DType.INT64);
            for (int i = 0; i < col.size(); i++) {
                Object v = col.get(i);
                boolean match = (v == null && "null".equals(u)) || (v != null && v.toString().equals(u));
                oc.add(match ? 1L : 0L);
            }
            result.addColumn(oc);
        }
        return result;
    }

    /** pd.unique — unique values from a column (preserves insertion order). */
    public static List<Object> unique(DataFrame df, String columnName) {
        Column col = df.column(columnName);
        LinkedHashSet<Object> set = new LinkedHashSet<>();
        for (int i = 0; i < col.size(); i++) set.add(col.get(i));
        return new ArrayList<>(set);
    }

    /** pd.value_counts — sorted frequency map for a column. */
    public static Map<Object, Long> value_counts(DataFrame df, String columnName) {
        Column col = df.column(columnName);
        Map<Object, Long> result = new LinkedHashMap<>();
        for (int i = 0; i < col.size(); i++) {
            Object v = col.get(i);
            result.merge(v, 1L, Long::sum);
        }
        return result.entrySet().stream()
                .sorted(Map.Entry.<Object, Long>comparingByValue().reversed())
                .collect(Collectors.toMap(
                        Map.Entry::getKey, Map.Entry::getValue,
                        (a, b) -> a, LinkedHashMap::new));
    }

    /** pd.isna — boolean frame marking nulls. */
    public static DataFrame isna(DataFrame df) {
        DataFrame out = DataFrame.create();
        for (Column c : df.columns()) {
            Column nc = new Column(c.name(), Column.DType.BOOLEAN);
            for (int i = 0; i < c.size(); i++) nc.add(c.get(i) == null);
            out.addColumn(nc);
        }
        return out;
    }

    /** pd.notna — inverse of isna. */
    public static DataFrame notna(DataFrame df) {
        DataFrame out = DataFrame.create();
        for (Column c : df.columns()) {
            Column nc = new Column(c.name(), Column.DType.BOOLEAN);
            for (int i = 0; i < c.size(); i++) nc.add(c.get(i) != null);
            out.addColumn(nc);
        }
        return df;
    }

    /** pd.dropna — drop rows with any null value. */
    public static DataFrame dropna(DataFrame df) {
        DataFrame result = DataFrame.create();
        for (Column c : df.columns()) result.addColumn(c.name(), c.dtype());
        for (int i = 0; i < df.rowCount(); i++) {
            boolean hasNull = false;
            for (Column c : df.columns()) {
                if (c.get(i) == null) { hasNull = true; break; }
            }
            if (!hasNull) {
                int ri = result.addRow();
                for (Column c : df.columns()) result.set(ri, c.name(), c.get(i));
            }
        }
        return result;
    }

    /** pd.fillna — fill null cells with a constant value. */
    public static DataFrame fillna(DataFrame df, Object value) {
        DataFrame result = df.copy();
        for (Column c : result.columns()) {
            for (int i = 0; i < c.size(); i++) {
                if (c.get(i) == null) c.set(i, value);
            }
        }
        return result;
    }

    /** pd.DataFrame.astype — cast columns. */
    public static DataFrame astype(DataFrame df, String columnName, Column.DType dtype) {
        DataFrame result = df.copy();
        Column c = result.column(columnName);
        for (int i = 0; i < c.size(); i++) {
            Object v = c.get(i);
            c.set(i, castValue(v, dtype));
        }
        return result;
    }

    /** pd.DataFrame.copy — shallow copy. */
    public static DataFrame copy(DataFrame df) {
        return df.copy();
    }

    /** pd.melt — wide → long. */
    public static DataFrame melt(DataFrame df, List<String> idVars, List<String> valueVars,
            String varName, String valueName) {
        if (varName == null) varName = "variable";
        if (valueName == null) valueName = "value";
        if (valueVars == null) {
            valueVars = new ArrayList<>();
            for (Column c : df.columns()) {
                if (!idVars.contains(c.name())) valueVars.add(c.name());
            }
        }
        DataFrame out = DataFrame.create();
        for (String id : idVars) out.addColumn(id, df.column(id).dtype());
        out.addColumn(varName, Column.DType.STRING);
        out.addColumn(valueName, Column.DType.STRING);
        for (int i = 0; i < df.rowCount(); i++) {
            for (String v : valueVars) {
                int ri = out.addRow();
                for (String id : idVars) out.set(ri, id, df.column(id).get(i));
                out.set(ri, varName, v);
                out.set(ri, valueName, df.column(v).get(i));
            }
        }
        return out;
    }

    /** pd.pivot — build a pivot table. */
    public static DataFrame pivot(DataFrame df, String indexCol, String columnsCol, String valuesCol) {
        Column idx = df.column(indexCol);
        Column col = df.column(columnsCol);
        Column val = valuesCol == null ? null : df.column(valuesCol);

        LinkedHashSet<String> idxKeys = new LinkedHashSet<>();
        LinkedHashSet<String> colKeys = new LinkedHashSet<>();
        for (int i = 0; i < df.rowCount(); i++) {
            idxKeys.add(stringify(idx.get(i)));
            colKeys.add(stringify(col.get(i)));
        }

        // Aggregate by (index, columns) using a list of values
        Map<String, Map<String, List<Object>>> acc = new LinkedHashMap<>();
        for (String rk : idxKeys) {
            Map<String, List<Object>> m = new LinkedHashMap<>();
            for (String ck : colKeys) m.put(ck, new ArrayList<>());
            acc.put(rk, m);
        }
        for (int i = 0; i < df.rowCount(); i++) {
            String rk = stringify(idx.get(i));
            String ck = stringify(col.get(i));
            Object v = val == null ? 1L : val.get(i);
            acc.get(rk).get(ck).add(v);
        }

        DataFrame out = DataFrame.create();
        out.addColumn(indexCol, Column.DType.STRING);
        for (String ck : colKeys) out.addColumn(ck, val == null ? Column.DType.INT64 : val.dtype());
        for (String rk : idxKeys) {
            int ri = out.addRow();
            out.set(ri, indexCol, rk);
            for (String ck : colKeys) {
                List<Object> vals = acc.get(rk).get(ck);
                if (vals.isEmpty()) out.set(ri, ck, null);
                else if (vals.size() == 1) out.set(ri, ck, vals.get(0));
                else {
                    if (vals.get(0) instanceof Number) {
                        double s = 0;
                        for (Object o : vals) s += ((Number) o).doubleValue();
                        out.set(ri, ck, s);
                    } else {
                        out.set(ri, ck, vals.get(0));
                    }
                }
            }
        }
        return out;
    }

    /** pd.pivot_table — alias of {@link DataFrame#pivotTable(String, String, String, AggFunction)}. */
    public static DataFrame pivot_table(DataFrame df, String indexCol, String columnsCol,
            String valuesCol, AggFunction aggFunc) {
        return df.pivotTable(indexCol, columnsCol, valuesCol, aggFunc);
    }

    public static DataFrame pivot_table(DataFrame df, String indexCol, String columnsCol,
            String valuesCol, String aggFunc) {
        AggFunction af = AggFunction.valueOf(aggFunc == null ? "MEAN" : aggFunc.toUpperCase(java.util.Locale.ROOT));
        return df.pivotTable(indexCol, columnsCol, valuesCol, af);
    }

    public static DataFrame pivot_table(DataFrame df, String indexCol, String columnsCol,
            String valuesCol) {
        return df.pivotTable(indexCol, columnsCol, valuesCol, AggFunction.MEAN);
    }

    /** pd.DataFrame.describe — numeric column statistics as DataFrame. */
    public static DataFrame describe(DataFrame df) {
        return describe_stats(df);
    }

    /** pd.DataFrame.info — print schema/summary (returns the input for chaining). */
    public static DataFrame info(DataFrame df) {
        df.printSchema();
        return df;
    }

    /** Convert {@code describeStats()} result map to a descriptive DataFrame. */
    public static DataFrame describe_stats(DataFrame df) {
        Map<String, List<Double>> stats = df.describeStats();
        DataFrame result = DataFrame.create();
        result.addColumn("statistic", Column.DType.STRING);
        for (Map.Entry<String, List<Double>> e : stats.entrySet()) {
            if (e.getValue() != null && !e.getValue().isEmpty()) {
                Column col = new Column(e.getKey(), Column.DType.FLOAT64);
                for (Double v : e.getValue()) col.add(v);
                result.addColumn(col);
            }
        }
        return result;
    }

    /** pd.options — returns a mutable singleton of options. */
    public static PandasOptions options() {
        return PandasOptions.INSTANCE;
    }

    // =====================================================================
    // 15. Misc helpers
    // =====================================================================

    /** pd.show_versions — print version info (no-op stub). */
    public static void show_versions() {
        System.out.println("Pandas (JavaCPP) — v1.0.0");
        System.out.println("Backend: " + DataFrame.class.getPackage().getName());
    }

    /** pd.test — placeholder to mirror the pandas entry point. */
    public static void test() {
        show_versions();
        make_mixed_dataframe().printSchema();
    }

    /** pd.RangeIndex — equivalent to a length-based single-column index frame. */
    public static DataFrame RangeIndex(int start, int stop, int step) {
        DataFrame df = DataFrame.create();
        df.addColumn("index", Column.DType.INT64);
        for (int i = start; i < stop; i += step) {
            int ri = df.addRow();
            df.set(ri, "index", (long) i);
        }
        return df;
    }

    public static DataFrame RangeIndex(int stop) {
        return RangeIndex(0, stop, 1);
    }

    /** pd.Index — alias for a single-column DataFrame representing an index. */
    public static DataFrame Index(List<?> values, String name) {
        DataFrame df = DataFrame.create();
        String col = name == null ? "index" : name;
        Column.DType dtype = values == null || values.isEmpty() ? Column.DType.STRING : inferDType(values.get(0));
        df.addColumn(col, dtype);
        if (values != null) {
            for (Object v : values) {
                int ri = df.addRow();
                df.set(ri, col, v);
            }
        }
        return df;
    }

    public static DataFrame Index(int[] values) {
        List<Integer> list = new ArrayList<>(values.length);
        for (int v : values) list.add(v);
        return Index(list, "index");
    }

    public static DataFrame Index(long[] values) {
        List<Long> list = new ArrayList<>(values.length);
        for (long v : values) list.add(v);
        return Index(list, "index");
    }

    /** pd.MultiIndex — multi-column index helper. */
    public static DataFrame MultiIndex(List<List<?>> levels, List<String> names) {
        if (levels == null || levels.isEmpty()) return DataFrame.create();
        int rows = 1;
        for (List<?> l : levels) rows *= l.size();
        DataFrame df = DataFrame.create();
        Column.DType dt = levels.get(0).isEmpty() ? Column.DType.STRING : inferDType(levels.get(0).get(0));
        for (int i = 0; i < levels.size(); i++) {
            String n = (names != null && i < names.size()) ? names.get(i) : ("level_" + i);
            df.addColumn(n, dt);
        }
        int[] idx = new int[levels.size()];
        for (int r = 0; r < rows; r++) {
            int ri = df.addRow();
            for (int i = 0; i < levels.size(); i++) {
                List<?> lvl = levels.get(i);
                df.set(ri, (names != null && i < names.size()) ? names.get(i) : ("level_" + i),
                        lvl.get(idx[i]));
            }
            for (int i = levels.size() - 1; i >= 0; i--) {
                idx[i]++;
                if (idx[i] < levels.get(i).size()) break;
                idx[i] = 0;
            }
        }
        return df;
    }

    /** pd.eval — evaluate a column expression against a DataFrame context. */
    public static DataFrame eval(DataFrame context, String expression) {
        return QueryEval.eval(context, expression);
    }

    public static DataFrame eval(DataFrame context, String expression, Map<String, Object> localDict) {
        return QueryEval.eval(context, expression, localDict);
    }

    public static Column eval_column(DataFrame df, String expr) {
        return QueryEval.evalColumn(df, expr, null);
    }

    public static Column eval_column(DataFrame df, String expr, Map<String, Object> localDict) {
        return QueryEval.evalColumn(df, expr, localDict);
    }

    /** pd.to_numeric — coerce column to FLOAT64. */
    public static DataFrame to_numeric(DataFrame df, String columnName) {
        Column c = df.column(columnName);
        DataFrame result = df.copy();
        Column target = result.column(columnName);
        for (int i = 0; i < target.size(); i++) {
            Object v = target.get(i);
            if (v == null) { target.set(i, null); continue; }
            if (v instanceof Number) target.set(i, ((Number) v).doubleValue());
            else target.set(i, Double.parseDouble(v.toString()));
        }
        return result;
    }

    /** pd.cut — bin numeric column into discrete intervals. */
    public static DataFrame cut(DataFrame df, String columnName, double[] bins) {
        Column c = df.column(columnName);
        double[] b = bins.clone();
        Arrays.sort(b);
        DataFrame result = DataFrame.create();
        result.addColumn(columnName, c.dtype());
        result.addColumn(columnName + "_bin", Column.DType.STRING);
        for (int i = 0; i < c.size(); i++) {
            Object v = c.get(i);
            int ri = result.addRow();
            result.set(ri, columnName, v);
            if (v == null) {
                result.set(ri, columnName + "_bin", "null");
                continue;
            }
            double dv = ((Number) v).doubleValue();
            String label;
            if (dv < b[0]) label = "(" + b[0] + ", " + b[0] + "]";
            else if (dv >= b[b.length - 1]) label = "(" + b[b.length - 1] + ", inf]";
            else {
                int idx = 0;
                for (int j = 0; j < b.length - 1; j++) { if (dv >= b[j] && dv < b[j + 1]) { idx = j; break; } }
                label = "(" + b[idx] + ", " + b[idx + 1] + "]";
            }
            result.set(ri, columnName + "_bin", label);
        }
        return result;
    }

    /** pd.qcut — quantile-based binning. */
    public static DataFrame qcut(DataFrame df, String columnName, int q) {
        Column c = df.column(columnName);
        double[] vals = new double[c.size()];
        for (int i = 0; i < c.size(); i++) vals[i] = c.get(i) == null ? Double.NaN : ((Number) c.get(i)).doubleValue();
        double[] sorted = vals.clone();
        Arrays.sort(sorted);
        double[] quantiles = new double[q + 1];
        for (int i = 0; i <= q; i++) quantiles[i] = sorted[(int) Math.round(i * (sorted.length - 1.0) / q)];
        return cut(df, columnName, quantiles);
    }

    // =====================================================================
    // 16. Helpers
    // =====================================================================

    private static String fixIso(String s) {
        if (s == null) return null;
        String v = s.trim();
        if (v.length() == 10) return v + "T00:00:00Z";
        if (v.length() == 19) return v + "Z";
        return v;
    }

    private static ChronoUnit parseFreq(String freq) {
        if (freq == null) return ChronoUnit.DAYS;
        String f = freq.trim().toUpperCase(Locale.ROOT);
        return switch (f) {
            case "D", "DAY", "DAYS" -> ChronoUnit.DAYS;
            case "H", "HOUR", "HOURS" -> ChronoUnit.HOURS;
            case "T", "MIN", "MINUTE", "MINUTES" -> ChronoUnit.MINUTES;
            case "S", "SEC", "SECOND", "SECONDS" -> ChronoUnit.SECONDS;
            case "L", "MS", "MILLISECOND", "MILLISECONDS" -> ChronoUnit.MILLIS;
            case "U", "US", "MICROSECOND", "MICROSECONDS" -> ChronoUnit.MICROS;
            case "N", "NS", "NANOSECOND", "NANOSECONDS" -> ChronoUnit.NANOS;
            case "W", "WEEK", "WEEKS" -> ChronoUnit.WEEKS;
            case "M", "MONTH", "MONTHS" -> ChronoUnit.MONTHS;
            case "Y", "YEAR", "YEARS" -> ChronoUnit.YEARS;
            default -> ChronoUnit.DAYS;
        };
    }

    private static String stringify(Object v) {
        return v == null ? "null" : v.toString();
    }

    private static Column.DType inferDType(Object v) {
        if (v == null) return Column.DType.STRING;
        if (v instanceof Double || v instanceof Float) return Column.DType.FLOAT64;
        if (v instanceof Long || v instanceof Integer || v instanceof Short || v instanceof Byte)
            return Column.DType.INT64;
        if (v instanceof Boolean) return Column.DType.BOOLEAN;
        if (v instanceof java.time.temporal.Temporal) return Column.DType.DATETIME;
        return Column.DType.STRING;
    }

    private static Object castValue(Object v, Column.DType dtype) {
        if (v == null) return null;
        return switch (dtype) {
            case FLOAT64 -> v instanceof Number ? ((Number) v).doubleValue() : Double.parseDouble(v.toString());
            case FLOAT32 -> v instanceof Number ? ((Number) v).floatValue() : Float.parseFloat(v.toString());
            case INT64 -> v instanceof Number ? ((Number) v).longValue() : Long.parseLong(v.toString());
            case INT32 -> v instanceof Number ? ((Number) v).intValue() : Integer.parseInt(v.toString());
            case BOOLEAN -> v instanceof Boolean ? v : Boolean.parseBoolean(v.toString());
            case STRING -> v.toString();
            default -> v;
        };
    }

    // =====================================================================
    // 17. Public data classes
    // =====================================================================

    /** Return value for {@link #factorize(List)}. */
    public static class FactorizeResult {
        public int[] codes;
        public List<Object> uniques;
    }

    /** Mutable pd.options equivalent (display.*, mode.*). */
    public static final class PandasOptions {
        public static final PandasOptions INSTANCE = new PandasOptions();

        public int display_max_rows = 60;
        public int display_max_cols = 20;
        public int display_width = 120;
        public String display_float_format = null;
        public String mode_chained_assignment = "warn";

        private PandasOptions() {}
    }

    /** pd.api.types.* isna / notna aliases accessible on {@link DataFrame} via these. */
    public static boolean isna(Object v) {
        return v == null;
    }

    public static boolean notna(Object v) {
        return v != null;
    }
}
