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
package org.bytedeco.pytorch.rl.gymnasium.logger;

/**
 * Terminal colour helpers.
 *
 * <p>★ Python parity ★ — direct port of {@code gymnasium/utils/colorize.py}:</p>
 *
 * <pre>{@code
 * color2num = dict(gray=30, red=31, green=32, yellow=33, blue=34,
 *                  magenta=35, cyan=36, white=37, crimson=38)
 *
 * def colorize(string, color, bold=False, highlight=False):
 *     attr = []
 *     num = color2num[color]
 *     if highlight:
 *         num += 10
 *     attr.append(str(num))
 *     if bold:
 *         attr.append("1")
 *     attrs = ";".join(attr)
 *     return f"\x1b[{attrs}m{string}\x1b[0m"
 * }</pre>
 *
 * <p>The colour codes are the standard ANSI SGR parameters, so the output is
 * byte-identical to Python's.</p>
 */
public final class Colorize {

    /** ANSI SGR codes for the supported colours. */
    private static final String[] COLOR_2_NUM = {
        "gray", "red", "green", "yellow", "blue", "magenta", "cyan", "white", "crimson"
    };

    /** The ANSI numeric codes, in the same order as {@link #COLOR_2_NUM}. */
    private static final int[] NUM_2_CODE = {30, 31, 32, 33, 34, 35, 36, 37, 38};

    /**
     * Look up the ANSI numeric code for a colour name.
     *
     * @param color the colour name
     * @return the ANSI SGR code
     * @throws IllegalArgumentException if the colour is unknown
     */
    public static int color2num(String color) {
        for (int i = 0; i < COLOR_2_NUM.length; i++) {
            if (COLOR_2_NUM[i].equals(color)) {
                return NUM_2_CODE[i];
            }
        }
        throw new IllegalArgumentException("Unknown color: " + color
                + ". Expected one of " + java.util.Arrays.toString(COLOR_2_NUM));
    }

    /**
     * Surround a string with the appropriate terminal colour codes.
     *
     * @param string the message to colourise
     * @param color one of gray, red, green, yellow, blue, magenta, cyan, white, crimson
     * @param bold whether to bold the string
     * @param highlight whether to use the bright background variant
     * @return the colourised string
     */
    public static String colorize(String string, String color, boolean bold, boolean highlight) {
        StringBuilder attr = new StringBuilder();
        int num = color2num(color);
        if (highlight) {
            num += 10;
        }
        attr.append(num);
        if (bold) {
            attr.append(";1");
        }
        return "\u001b[" + attr + "m" + string + "\u001b[0m";
    }

    /**
     * Surround a string with the appropriate terminal colour codes.
     *
     * @param string the message to colourise
     * @param color the colour name
     * @return the colourised string
     */
    public static String colorize(String string, String color) {
        return colorize(string, color, false, false);
    }

    private Colorize() {
        // Utility class
    }
}
