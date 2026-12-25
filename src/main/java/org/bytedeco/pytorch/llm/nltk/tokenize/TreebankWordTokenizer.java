/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.nltk.tokenize;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * NLTK-compatible {@code TreebankWordTokenizer} (Penn Treebank SED script).
 *
 * <p>Port of the exact regex sequence from {@code nltk.tokenize.treebank}:
 * starting quotes, punctuation, parentheses, dashes, padding, ending quotes,
 * and MacIntyre contractions. Preserves decimals, emails and hyphenated model
 * identifiers without ad-hoc sentinels.</p>
 */
public final class TreebankWordTokenizer {

    private static final Pattern[] STARTING_QUOTES = {
        Pattern.compile("^\""),
        Pattern.compile("(``)"),
        Pattern.compile("([ \\(\\[{<])(\"|'{2})")
    };
    private static final String[] STARTING_SUBS = {"``", " $1 ", "$1 `` "};

    private static final Pattern[] PUNCTUATION = {
        Pattern.compile("([:,])([^\\d])"),
        Pattern.compile("([:,])$"),
        Pattern.compile("\\.\\.\\."),
        Pattern.compile("[;@#$%&]"),
        Pattern.compile("([^\\.])(\\.)([\\]\\)}>\"']*)\\s*$"),
        Pattern.compile("[?!]"),
        Pattern.compile("([^'])' ")
    };
    private static final String[] PUNCT_SUBS = {
        " $1 $2", " $1 ", " ... ", " $0 ", "$1 $2$3 ", " $0 ", "$1 ' "
    };

    private static final Pattern PARENS_BRACKETS = Pattern.compile("[\\]\\[\\(\\)\\{\\}\\<\\>]");
    private static final Pattern DOUBLE_DASHES = Pattern.compile("--");
    private static final Pattern[] ENDING_QUOTES = {
        Pattern.compile("''"),
        Pattern.compile("\""),
        Pattern.compile("([^' ])('[sS]|'[mM]|'[dD]|') "),
        Pattern.compile("([^' ])('ll|'LL|'re|'RE|'ve|'VE|n't|N'T) ")
    };
    private static final String[] ENDING_SUBS = {" '' ", " '' ", "$1 $2 ", "$1 $2 "};

    private static final String[] CONTRACTIONS2 = {
        "(?i)\\b(can)(not)\\b", "(?i)\\b(d)( 'll )?\\b",
        "(?i)\\b(wo)(n't)\\b", "(?i)\\b(sha)(n't)\\b",
        "(?i)\\b(i)('m)\\b", "(?i)\\b(i)('ve)\\b",
        "(?i)\\b(i)('ll)\\b", "(?i)\\b(i)('d)\\b",
        "(?i)\\b(you)('re)\\b", "(?i)\\b(you)('ve)\\b",
        "(?i)\\b(you)('ll)\\b", "(?i)\\b(you)('d)\\b",
        "(?i)\\b(he)('s)\\b", "(?i)\\b(he)('ll)\\b",
        "(?i)\\b(he)('d)\\b", "(?i)\\b(she)('s)\\b",
        "(?i)\\b(she)('ll)\\b", "(?i)\\b(she)('d)\\b",
        "(?i)\\b(it)('s)\\b", "(?i)\\b(it)('ll)\\b",
        "(?i)\\b(it)('d)\\b", "(?i)\\b(we)('re)\\b",
        "(?i)\\b(we)('ve)\\b", "(?i)\\b(we)('ll)\\b",
        "(?i)\\b(we)('d)\\b", "(?i)\\b(they)('re)\\b",
        "(?i)\\b(they)('ve)\\b", "(?i)\\b(they)('ll)\\b",
        "(?i)\\b(they)('d)\\b", "(?i)\\b(there)('s)\\b",
        "(?i)\\b(that)('s)\\b", "(?i)\\b(what)('s)\\b",
        "(?i)\\b(who)('s)\\b", "(?i)\\b(where)('s)\\b",
        "(?i)\\b(how)('s)\\b", "(?i)\\b(let)('s)\\b"
    };

    public List<String> tokenize(String text) {
        List<String> out = new ArrayList<>();
        if (text == null || text.isEmpty()) return out;
        String s = text;
        for (int i = 0; i < STARTING_QUOTES.length; i++) {
            s = STARTING_QUOTES[i].matcher(s).replaceAll(STARTING_SUBS[i]);
        }
        for (int i = 0; i < PUNCTUATION.length; i++) {
            s = PUNCTUATION[i].matcher(s).replaceAll(PUNCT_SUBS[i]);
        }
        s = PARENS_BRACKETS.matcher(s).replaceAll(" $0 ");
        s = DOUBLE_DASHES.matcher(s).replaceAll(" -- ");
        s = " " + s + " ";
        for (int i = 0; i < ENDING_QUOTES.length; i++) {
            s = ENDING_QUOTES[i].matcher(s).replaceAll(ENDING_SUBS[i]);
        }
        Matcher cm;
        for (String c : CONTRACTIONS2) {
            cm = Pattern.compile(c).matcher(s);
            s = cm.replaceAll(" $1 $2 ");
        }
        for (String tok : s.split("\\s+")) {
            if (!tok.isEmpty()) out.add(tok);
        }
        return out;
    }

    public static List<String> tokenizeStatic(String text) {
        return new TreebankWordTokenizer().tokenize(text);
    }
}
