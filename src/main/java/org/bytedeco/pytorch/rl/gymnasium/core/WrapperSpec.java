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

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A specification for recording wrapper configurations.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/envs/registration.py} {@code @dataclass WrapperSpec}:</p>
 *
 * <pre>{@code
 * @dataclass
 * class WrapperSpec:
 *     name: str
 *     entry_point: str
 *     kwargs: dict[str, Any] | None
 * }</pre>
 */
public class WrapperSpec {

    /** The name of the wrapper. */
    private final String name;

    /** The location of the wrapper to create from. */
    private final String entryPoint;

    /** Additional keyword arguments passed to the wrapper. */
    private final Map<String, Object> kwargs;

    /**
     * Create a wrapper specification.
     *
     * @param name the name of the wrapper
     * @param entryPoint the entry point of the wrapper
     * @param kwargs the keyword arguments, or {@code null} when the wrapper
     *                does not inherit from {@code RecordConstructorArgs}
     */
    public WrapperSpec(String name, String entryPoint, Map<String, Object> kwargs) {
        this.name = name;
        this.entryPoint = entryPoint;
        this.kwargs = kwargs == null ? null : new LinkedHashMap<>(kwargs);
    }

    /**
     * The name of the wrapper.
     *
     * @return the wrapper name
     */
    public String getName() {
        return name;
    }

    /**
     * The location of the wrapper to create from.
     *
     * @return the entry point
     */
    public String getEntryPoint() {
        return entryPoint;
    }

    /**
     * The keyword arguments passed to the wrapper.
     *
     * @return the keyword arguments, or {@code null}
     */
    public Map<String, Object> getKwargs() {
        return kwargs;
    }

    /**
     * Convert to a JSON-compatible map.
     *
     * @return the map representation
     */
    public Map<String, Object> toMap() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("name", name);
        map.put("entry_point", entryPoint);
        map.put("kwargs", kwargs);
        return map;
    }

    @Override
    public String toString() {
        return "WrapperSpec{name='" + name + "', entryPoint='" + entryPoint + "', kwargs=" + kwargs + "}";
    }
}
