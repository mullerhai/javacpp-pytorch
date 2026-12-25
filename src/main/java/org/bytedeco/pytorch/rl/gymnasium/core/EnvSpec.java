/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.gymnasium.core;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * A specification for creating environments with {@code Gymnasium.make}.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/envs/registration.py} {@code @dataclass EnvSpec}:</p>
 *
 * <pre>{@code
 * @dataclass
 * class EnvSpec:
 *     id: str
 *     entry_point: EnvCreator | str | None = field(default=None)
 *     reward_threshold: float | None = field(default=None)
 *     nondeterministic: bool = field(default=False)
 *     max_episode_steps: int | None = field(default=None)
 *     order_enforce: bool = field(default=True)
 *     disable_env_checker: bool = field(default=False)
 *     kwargs: dict[str, Any] = field(default_factory=dict)
 *     namespace: str | None = field(init=False)
 *     name: str = field(init=False)
 *     version: int | None = field(init=False)
 *     additional_wrappers: tuple[WrapperSpec, ...] = field(default_factory=tuple)
 *     vector_entry_point: VectorEnvCreator | str | None = field(default=None)
 * }</pre>
 *
 * <p>The {@code namespace}, {@code name} and {@code version} are derived from
 * the {@code id} by {@link #parseEnvId(String)}, exactly like upstream's
 * {@code __post_init__}.</p>
 *
 * @param <ObsType> The observation type
 * @param <ActType> The action type
 */
public class EnvSpec<ObsType, ActType> {

    /**
     * The environment ID pattern.
     *
     * <p>★ Python parity ★ — {@code ENV_ID_RE}.</p>
     */
    private static final Pattern ENV_ID_RE = Pattern.compile(
            "^(?:(?<namespace>[\\w:-]+)/)?(?:(?<name>[\\w:.-]+?))(?:-v(?<version>\\d+))?$");

    /** Environment ID (e.g., "CartPole-v1") */
    private final String id;

    /** Environment entry point (fully qualified class name or lambda) */
    private final String entryPoint;

    /** Observation space */
    private final Space<ObsType> observationSpace;

    /** Action space */
    private final Space<ActType> actionSpace;

    /** Maximum episode steps (null for unlimited) */
    private final Integer maxEpisodeSteps;

    /** Reward threshold for "solved" */
    private final Double rewardThreshold;

    /** Namespace (e.g., "gymnasium", "my_envs") */
    private final String namespace;

    /** Additional metadata */
    private final Map<String, Object> additionalConfigs;

    /** Whether the observation cannot be repeated with the same RNG state. */
    private boolean nondeterministic = false;

    /** Whether {@code reset()} must precede {@code step()} / {@code render()}. */
    private boolean orderEnforce = true;

    /** Whether the passive environment checker wrapper is disabled. */
    private boolean disableEnvChecker = false;

    /** The keyword arguments passed to the environment constructor. */
    private final Map<String, Object> kwargs;

    /** The name parsed from the ID. */
    private final String name;

    /** The version parsed from the ID. */
    private final Integer version;

    /** The additional wrappers applied by {@code make()}. */
    private final List<WrapperSpec> additionalWrappers;

    /** The vectorised environment entry point. */
    private final String vectorEntryPoint;

    /**
     * Create a new EnvSpec.
     */
    public EnvSpec(
            String id,
            String entryPoint,
            Space<ObsType> observationSpace,
            Space<ActType> actionSpace,
            Integer maxEpisodeSteps,
            Double rewardThreshold,
            String namespace,
            Map<String, Object> additionalConfigs) {
        this.id = Objects.requireNonNull(id, "id cannot be null");
        this.entryPoint = entryPoint;
        this.observationSpace = observationSpace;
        this.actionSpace = actionSpace;
        this.maxEpisodeSteps = maxEpisodeSteps;
        this.rewardThreshold = rewardThreshold;
        this.namespace = namespace;
        this.additionalConfigs = additionalConfigs != null ? additionalConfigs : Map.of();
        this.kwargs = new LinkedHashMap<>();
        this.additionalWrappers = new ArrayList<>();
        this.vectorEntryPoint = null;

        // ★ Python parity — `__post_init__` parses namespace/name/version
        // from the ID.
        String[] parsed = parseEnvId(id);
        this.name = parsed[1];
        this.version = parsed[2] == null ? null : Integer.valueOf(parsed[2]);
    }

    /**
     * Create a new EnvSpec with minimal parameters.
     */
    public EnvSpec(
            String id,
            Space<ObsType> observationSpace,
            Space<ActType> actionSpace) {
        this(id, null, observationSpace, actionSpace, null, null, null, null);
    }

    /**
     * Create a new EnvSpec with namespace.
     */
    public EnvSpec(
            String id,
            String namespace,
            Space<ObsType> observationSpace,
            Space<ActType> actionSpace) {
        this(id, null, observationSpace, actionSpace, null, null, namespace, null);
    }

    /**
     * Create a fully-specified EnvSpec, mirroring upstream's dataclass.
     *
     * @param id the environment ID
     * @param entryPoint the entry point
     * @param rewardThreshold the reward threshold
     * @param nondeterministic whether the observation is non-deterministic
     * @param maxEpisodeSteps the time limit
     * @param orderEnforce whether to enforce reset-before-step
     * @param disableEnvChecker whether to disable the passive checker
     * @param kwargs the constructor keyword arguments
     * @param vectorEntryPoint the vectorised entry point
     */
    public EnvSpec(
            String id,
            String entryPoint,
            Double rewardThreshold,
            boolean nondeterministic,
            Integer maxEpisodeSteps,
            boolean orderEnforce,
            boolean disableEnvChecker,
            Map<String, Object> kwargs,
            String vectorEntryPoint) {
        this.id = Objects.requireNonNull(id, "id cannot be null");
        this.entryPoint = entryPoint;
        this.observationSpace = null;
        this.actionSpace = null;
        this.maxEpisodeSteps = maxEpisodeSteps;
        this.rewardThreshold = rewardThreshold;
        this.namespace = null;
        this.additionalConfigs = Map.of();
        this.nondeterministic = nondeterministic;
        this.orderEnforce = orderEnforce;
        this.disableEnvChecker = disableEnvChecker;
        this.kwargs = kwargs != null ? new LinkedHashMap<>(kwargs) : new LinkedHashMap<>();
        this.additionalWrappers = new ArrayList<>();
        this.vectorEntryPoint = vectorEntryPoint;

        String[] parsed = parseEnvId(id);
        this.name = parsed[1];
        this.version = parsed[2] == null ? null : Integer.valueOf(parsed[2]);
    }

    /**
     * Parse the environment ID and derive the namespace, name and version.
     *
     * <p>★ Python parity ★ — direct port of {@code EnvSpec.__post_init__}:</p>
     *
     * <pre>{@code
     * def __post_init__(self):
     *     self.namespace, self.name, self.version = parse_env_id(self.id)
     * }</pre>
     *
     * <p>★ Java note ★ — Java's {@code final} fields are assigned in the
     * constructor, so the constructor performs the same work eagerly.
     * This method re-runs the derivation and returns the parsed values,
     * which keeps the Python-visible API available.</p>
     *
     * @return the array {@code [namespace, name, version]}
     */
    public String[] postInit() {
        return parseEnvId(id);
    }

    public String getId() {
        return id;
    }

    public String getEntryPoint() {
        return entryPoint;
    }

    public Space<ObsType> getObservationSpace() {
        return observationSpace;
    }

    public Space<ActType> getActionSpace() {
        return actionSpace;
    }

    public Integer getMaxEpisodeSteps() {
        return maxEpisodeSteps;
    }

    public Double getRewardThreshold() {
        return rewardThreshold;
    }

    public String getNamespace() {
        return namespace;
    }

    public Map<String, Object> getAdditionalConfigs() {
        return additionalConfigs;
    }

    /**
     * Whether the environment's observation is non-deterministic.
     *
     * @return {@code true} if the observation cannot be repeated
     */
    public boolean isNondeterministic() {
        return nondeterministic;
    }

    /**
     * Whether {@code reset()} must be called before {@code step()}.
     *
     * @return {@code true} if the order is enforced
     */
    public boolean isOrderEnforce() {
        return orderEnforce;
    }

    /**
     * Set whether {@code reset()} must be called before {@code step()}.
     *
     * @param orderEnforce the new value
     */
    public void setOrderEnforce(boolean orderEnforce) {
        this.orderEnforce = orderEnforce;
    }

    /**
     * Whether the passive environment checker is disabled.
     *
     * @return {@code true} if the checker is disabled
     */
    public boolean isDisableEnvChecker() {
        return disableEnvChecker;
    }

    /**
     * Set whether the passive environment checker is disabled.
     *
     * @param disableEnvChecker the new value
     */
    public void setDisableEnvChecker(boolean disableEnvChecker) {
        this.disableEnvChecker = disableEnvChecker;
    }

    /**
     * The keyword arguments passed to the environment constructor.
     *
     * @return the constructor keyword arguments
     */
    public Map<String, Object> getKwargs() {
        return Collections.unmodifiableMap(kwargs);
    }

    /**
     * Add a keyword argument for the environment constructor.
     *
     * @param key the argument name
     * @param value the argument value
     */
    public void putKwargs(String key, Object value) {
        kwargs.put(key, value);
    }

    /**
     * The name parsed from the environment ID.
     *
     * @return the environment name without the version suffix
     */
    public String getName() {
        return name;
    }

    /**
     * The version parsed from the environment ID.
     *
     * @return the version number, or {@code null}
     */
    public Integer getVersion() {
        return version;
    }

    /**
     * The additional wrappers applied by {@code make()}.
     *
     * @return the additional wrapper specifications
     */
    public List<WrapperSpec> getAdditionalWrappers() {
        return Collections.unmodifiableList(additionalWrappers);
    }

    /**
     * Add an additional wrapper specification.
     *
     * @param spec the wrapper specification
     */
    public void addAdditionalWrapper(WrapperSpec spec) {
        additionalWrappers.add(spec);
    }

    /**
     * The vectorised environment entry point.
     *
     * @return the vector entry point
     */
    public String getVectorEntryPoint() {
        return vectorEntryPoint;
    }

    /**
     * Get the full environment ID with namespace.
     */
    public String getFullId() {
        if (namespace != null && !namespace.isEmpty()) {
            return namespace + "/" + id;
        }
        return id;
    }

    /**
     * Pretty-print the environment specification.
     *
     * <p>★ Python parity ★ — direct port of {@code EnvSpec.pprint}.</p>
     *
     * @param disablePrint if {@code true}, return the output instead of printing it
     * @param includeEntryPoints whether to include the entry points
     * @param printAll whether to include the variables with default values
     * @return the pretty-printed output when {@code disablePrint} is {@code true}
     */
    public String pprint(boolean disablePrint, boolean includeEntryPoints, boolean printAll) {
        StringBuilder output = new StringBuilder();
        output.append("id=").append(id);
        if (printAll || includeEntryPoints) {
            output.append("\nentry_point=").append(entryPoint);
        }
        if (printAll || rewardThreshold != null) {
            output.append("\nreward_threshold=").append(rewardThreshold);
        }
        if (printAll || nondeterministic) {
            output.append("\nnondeterministic=").append(nondeterministic);
        }
        if (printAll || maxEpisodeSteps != null) {
            output.append("\nmax_episode_steps=").append(maxEpisodeSteps);
        }
        if (printAll || !orderEnforce) {
            output.append("\norder_enforce=").append(orderEnforce);
        }
        if (printAll || disableEnvChecker) {
            output.append("\ndisable_env_checker=").append(disableEnvChecker);
        }
        if (printAll || !additionalWrappers.isEmpty()) {
            StringBuilder wrapperOutput = new StringBuilder();
            for (WrapperSpec wrapperSpec : additionalWrappers) {
                if (includeEntryPoints) {
                    wrapperOutput.append("\n\tname=").append(wrapperSpec.getName())
                            .append(", entry_point=").append(wrapperSpec.getEntryPoint())
                            .append(", kwargs=").append(wrapperSpec.getKwargs());
                } else {
                    wrapperOutput.append("\n\tname=").append(wrapperSpec.getName())
                            .append(", kwargs=").append(wrapperSpec.getKwargs());
                }
            }
            if (wrapperOutput.length() == 0) {
                output.append("\nadditional_wrappers=[]");
            } else {
                output.append("\nadditional_wrappers=[").append(wrapperOutput).append("\n]");
            }
        }
        if (disablePrint) {
            return output.toString();
        }
        System.out.println(output);
        return null;
    }

    /**
     * Convert the environment specification into a JSON-compatible string.
     *
     * <p>★ Python parity ★ — direct port of {@code EnvSpec.to_json}.</p>
     *
     * @return the JSON string
     */
    public String toJson() {
        Map<String, Object> spec = new LinkedHashMap<>();
        spec.put("id", id);
        spec.put("entry_point", entryPoint);
        spec.put("reward_threshold", rewardThreshold);
        spec.put("nondeterministic", nondeterministic);
        spec.put("max_episode_steps", maxEpisodeSteps);
        spec.put("order_enforce", orderEnforce);
        spec.put("disable_env_checker", disableEnvChecker);
        spec.put("kwargs", kwargs);
        List<Map<String, Object>> wrappers = new ArrayList<>();
        for (WrapperSpec w : additionalWrappers) {
            wrappers.add(w.toMap());
        }
        spec.put("additional_wrappers", wrappers);
        spec.put("vector_entry_point", vectorEntryPoint);

        StringBuilder sb = new StringBuilder("{");
        boolean first = true;
        for (Map.Entry<String, Object> e : spec.entrySet()) {
            if (!first) {
                sb.append(", ");
            }
            first = false;
            sb.append(jsonString(e.getKey())).append(": ").append(jsonValue(e.getValue()));
        }
        sb.append("}");
        return sb.toString();
    }

    /**
     * Create the environment described by this specification.
     *
     * <p>★ Python parity ★ — direct port of {@code EnvSpec.make}:</p>
     *
     * <pre>{@code
     * def make(self, **kwargs: Any) -> Env:
     *     """Calls ``make`` using the environment spec and any keyword arguments."""
     *     return make(self, **kwargs)
     * }</pre>
     *
     * @param kwargs the extra keyword arguments forwarded to the environment
     * @return the created environment
     */
    public org.bytedeco.pytorch.rl.gymnasium.core.Env<?, ?> make(Map<String, Object> kwargs) {
        return org.bytedeco.pytorch.rl.gymnasium.Gymnasium.make(this, kwargs);
    }

    /**
     * Create the environment described by this specification.
     *
     * @return the created environment
     */
    public org.bytedeco.pytorch.rl.gymnasium.core.Env<?, ?> make() {
        return make(Map.of());
    }

    /**
     * Check that the specification can be serialised to JSON.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code EnvSpec._check_can_jsonify}:</p>
     *
     * <pre>{@code
     * @staticmethod
     * def _check_can_jsonify(env_spec: dict[str, Any]) -> None:
     *     """Warns the user about serialisation failing if the spec contains a callable."""
     *     spec_name = env_spec["name"] if "name" in env_spec else env_spec["id"]
     *
     *     for key, value in env_spec.items():
     *         if callable(value):
     *             raise ValueError(
     *                 f"Callable found in {spec_name} for {key} attribute with value={value}. "
     *                 "Currently, Gymnasium does not support serialising callables."
     *             )
     * }</pre>
     *
     * @param envSpec the specification map
     * @throws IllegalArgumentException if the specification contains a callable
     */
    public static void checkCanJsonify(Map<String, Object> envSpec) {
        Object specName = envSpec.containsKey("name") ? envSpec.get("name") : envSpec.get("id");
        for (Map.Entry<String, Object> entry : envSpec.entrySet()) {
            if (isCallable(entry.getValue())) {
                throw new IllegalArgumentException(
                        "Callable found in " + specName + " for " + entry.getKey()
                                + " attribute with value=" + entry.getValue()
                                + ". Currently, Gymnasium does not support serialising callables.");
            }
        }
    }

    /**
     * Whether a value is a callable.
     *
     * <p>★ Python parity ★ — Python's {@code callable()} returns {@code true}
     * for functions, lambdas, classes and objects implementing
     * {@code __call__}.  The Java equivalent covers functional interfaces,
     * {@link Class} literals and {@link java.lang.reflect.Method} handles.</p>
     *
     * @param value the value
     * @return {@code true} if the value is callable
     */
    public static boolean isCallable(Object value) {
        if (value == null) {
            return false;
        }
        if (value instanceof Class || value instanceof java.lang.reflect.Method
                || value instanceof java.lang.reflect.Constructor) {
            return true;
        }
        if (value instanceof Runnable || value instanceof java.util.function.Function
                || value instanceof java.util.function.Supplier
                || value instanceof java.util.function.Consumer
                || value instanceof java.util.function.BiFunction
                || value instanceof java.util.function.Predicate) {
            return true;
        }
        // ★ Python parity — any object whose class declares a public
        //   `call()` method is callable, mirroring Python's `__call__`.
        try {
            value.getClass().getMethod("call");
            return true;
        } catch (NoSuchMethodException e) {
            return false;
        }
    }

    /**
     * Convert a JSON string into an environment specification.
     *
     * <p>★ Python parity ★ — direct port of {@code EnvSpec.from_json}:</p>
     *
     * <pre>{@code
     * @staticmethod
     * def from_json(json_env_spec: str) -> EnvSpec:
     *     parsed_env_spec = json.loads(json_env_spec)
     *
     *     applied_wrapper_specs: list[WrapperSpec] = []
     *     for wrapper_spec_json in parsed_env_spec.pop("additional_wrappers"):
     *         applied_wrapper_specs.append(WrapperSpec(**wrapper_spec_json))
     *
     *     try:
     *         env_spec = EnvSpec(**parsed_env_spec)
     *         env_spec.additional_wrappers = tuple(applied_wrapper_specs)
     *     except Exception as e:
     *         raise ValueError(
     *             f"An issue occurred when trying to make {parsed_env_spec} an EnvSpec"
     *         ) from e
     *
     *     return env_spec
     * }</pre>
     *
     * @param jsonEnvSpec the JSON string
     * @return the environment specification
     * @throws IllegalArgumentException if the JSON cannot be parsed
     */
    @SuppressWarnings("unchecked")
    public static EnvSpec<Object, Object> fromJson(String jsonEnvSpec) {
        Map<String, Object> parsed = (Map<String, Object>) GymnasiumJson.parse(jsonEnvSpec);
        List<Map<String, Object>> wrapperSpecs =
                (List<Map<String, Object>>) parsed.remove("additional_wrappers");
        List<WrapperSpec> applied = new ArrayList<>();
        if (wrapperSpecs != null) {
            for (Map<String, Object> wrapperSpec : wrapperSpecs) {
                try {
                    applied.add(new WrapperSpec(
                            (String) wrapperSpec.get("name"),
                            (String) wrapperSpec.get("entry_point"),
                            (Map<String, Object>) wrapperSpec.get("kwargs")));
                } catch (RuntimeException e) {
                    throw new IllegalArgumentException(
                            "An issue occurred when trying to make " + wrapperSpec + " a WrapperSpec", e);
                }
            }
        }
        try {
            EnvSpec<Object, Object> spec = new EnvSpec<>(
                    (String) parsed.get("id"),
                    (String) parsed.get("entry_point"),
                    null,
                    null,
                    parsed.get("max_episode_steps") instanceof Number
                            ? ((Number) parsed.get("max_episode_steps")).intValue() : null,
                    parsed.get("reward_threshold") instanceof Number
                            ? ((Number) parsed.get("reward_threshold")).doubleValue() : null,
                    null,
                    null);
            Object kwargs = parsed.get("kwargs");
            if (kwargs instanceof Map) {
                for (Map.Entry<String, Object> e : ((Map<String, Object>) kwargs).entrySet()) {
                    spec.putKwargs(e.getKey(), e.getValue());
                }
            }
            for (WrapperSpec w : applied) {
                spec.addAdditionalWrapper(w);
            }
            return spec;
        } catch (RuntimeException e) {
            throw new IllegalArgumentException(
                    "An issue occurred when trying to make " + parsed + " an EnvSpec", e);
        }
    }

    /**
     * Parse an environment ID into its namespace, name and version.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code gymnasium/envs/registration.py} {@code parse_env_id}.</p>
     *
     * @param id the environment ID
     * @return an array of {@code [namespace, name, version]}
     * @throws IllegalArgumentException if the ID does not match the pattern
     */
    public static String[] parseEnvId(String id) {
        Matcher matcher = ENV_ID_RE.matcher(id);
        if (!matcher.matches()) {
            throw new IllegalArgumentException(
                    "Malformed environment ID: " + id
                    + ". (Currently all IDs must be of the form [namespace/](env-name)-v(version). (namespace is optional))");
        }
        String namespace = matcher.group("namespace");
        String name = matcher.group("name");
        String version = matcher.group("version");
        return new String[]{namespace, name, version};
    }

    /**
     * Quote a string as a JSON string.
     *
     * @param s the string
     * @return the quoted string
     */
    private static String jsonString(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.append('"').toString();
    }

    /**
     * Render a value as JSON.
     *
     * @param value the value
     * @return the JSON representation
     */
    private static String jsonValue(Object value) {
        if (value == null) {
            return "null";
        }
        if (value instanceof Boolean || value instanceof Integer || value instanceof Long) {
            return String.valueOf(value);
        }
        if (value instanceof Double || value instanceof Float) {
            return String.valueOf(value);
        }
        if (value instanceof String) {
            return jsonString((String) value);
        }
        if (value instanceof Map) {
            StringBuilder sb = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<?, ?> e : ((Map<?, ?>) value).entrySet()) {
                if (!first) {
                    sb.append(", ");
                }
                first = false;
                sb.append(jsonString(String.valueOf(e.getKey())))
                        .append(": ").append(jsonValue(e.getValue()));
            }
            return sb.append("}").toString();
        }
        if (value instanceof Iterable) {
            StringBuilder sb = new StringBuilder("[");
            boolean first = true;
            for (Object o : (Iterable<?>) value) {
                if (!first) {
                    sb.append(", ");
                }
                first = false;
                sb.append(jsonValue(o));
            }
            return sb.append("]").toString();
        }
        return jsonString(String.valueOf(value));
    }

    @Override
    public String toString() {
        return String.format("EnvSpec{id='%s', obsSpace=%s, actSpace=%s, maxSteps=%s}",
            id, observationSpace, actionSpace, maxEpisodeSteps);
    }
}
