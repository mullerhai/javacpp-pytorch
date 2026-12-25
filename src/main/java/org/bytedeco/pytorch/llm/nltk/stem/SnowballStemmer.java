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
package org.bytedeco.pytorch.llm.nltk.stem;

import java.util.Map;

/**
 * English Snowball stemmer (Porter2), port of NLTK {@code SnowballStemmer("english")}.
 *
 * <p>Unlike the legacy Porter stemmer, English Snowball special-cases the
 * {@code gener / commun / arsen} prefixes and implements steps 0..5 with
 * R1/R2 regions, producing e.g. {@code generalizes -> general} vs Porter's
 * {@code gener}. Pure Java, no external corpora.</p>
 */
public final class SnowballStemmer {

    private static final String VOWELS = "aeiouy";
    private static final String[] DOUBLE_CONSONANTS = {"bb","dd","ff","gg","mm","nn","pp","rr","tt"};
    private static final String LI_ENDING = "cdeghkmnrt";
    private static final String[] STEP0 = {"'s'", "'s", "'"};
    private static final String[] STEP1A = {"sses", "ied", "ies", "us", "ss", "s"};
    private static final String[] STEP1B = {"eedly", "ingly", "edly", "eed", "ing", "ed"};
    private static final String[] STEP2 = {
        "ization","ational","fulness","ousness","iveness","tional","biliti","lessli",
        "entli","ation","alism","aliti","ousli","iviti","fulli","enci","anci","abli",
        "izer","ator","alli","bli","ogi","li"
    };
    private static final String[] STEP3 = {
        "ational","tional","alize","icate","iciti","ative","ical","ness","ful"
    };
    private static final String[] STEP4 = {
        "ement","ance","ence","able","ible","ment","ant","ent","ism","ate","iti",
        "ous","ive","ize","ion","al","er","ic"
    };
    private static final Map<String, String> SPECIAL = Map.ofEntries(
        Map.entry("skis","ski"), Map.entry("skies","sky"), Map.entry("dying","die"),
        Map.entry("lying","lie"), Map.entry("tying","tie"), Map.entry("idly","idl"),
        Map.entry("gently","gentl"), Map.entry("ugly","ugli"), Map.entry("early","earli"),
        Map.entry("only","onli"), Map.entry("singly","singl"), Map.entry("sky","sky"),
        Map.entry("news","news"), Map.entry("howe","howe"), Map.entry("atlas","atlas"),
        Map.entry("cosmos","cosmos"), Map.entry("bias","bias"), Map.entry("andes","andes"),
        Map.entry("inning","inning"), Map.entry("innings","inning"), Map.entry("outing","outing"),
        Map.entry("outings","outing"), Map.entry("canning","canning"), Map.entry("cannings","canning"),
        Map.entry("herring","herring"), Map.entry("herrings","herring"),
        Map.entry("earring","earring"), Map.entry("earrings","earing"),
        Map.entry("proceed","proceed"), Map.entry("proceeds","proceed"),
        Map.entry("proceeded","proceed"), Map.entry("proceeding","proceed"),
        Map.entry("exceed","exceed"), Map.entry("exceeds","exceed"),
        Map.entry("exceeded","exceed"), Map.entry("exceeding","exceed"),
        Map.entry("succeed","succeed"), Map.entry("succeeds","succeed"),
        Map.entry("succeeded","succeed"), Map.entry("succeeding","succeed")
    );
    private static final java.util.Set<String> STOPWORDS = java.util.Set.of(
        "a","about","above","after","again","against","ain","all","am","an","and","any","are",
        "as","at","be","because","been","before","being","below","between","both","but","by",
        "can","did","do","does","doing","don","down","during","each","few","for","from",
        "further","had","has","have","having","he","her","here","hers","herself","him",
        "himself","his","how","i","if","in","into","is","it","its","itself","just","me",
        "more","most","my","myself","no","nor","not","now","of","off","on","once","only",
        "or","other","our","ours","ourselves","out","over","own","s","same","she","should",
        "so","some","such","t","than","that","the","their","theirs","them","themselves",
        "then","there","these","they","this","those","through","to","too","under","until",
        "up","very","was","we","were","what","when","where","which","while","who","whom",
        "why","will","with","you","your","yours","yourself","yourselves"
    );

    private final String language;

    public SnowballStemmer() { this("english"); }
    public SnowballStemmer(String language) {
        this.language = language == null ? "english" : language.toLowerCase();
    }

    public String getLanguage() { return language; }

    private static boolean isVowel(char c) { return VOWELS.indexOf(c) >= 0; }

    private static boolean hasVowel(String s) {
        for (int i = 0; i < s.length(); i++) if (isVowel(s.charAt(i))) return true;
        return false;
    }

    private static String replaceSuffix(String w, String suffix, String repl) {
        return w.substring(0, w.length() - suffix.length()) + repl;
    }

    private static String[] r1r2(String word) {
        if (word.startsWith("gener") || word.startsWith("arsen")) {
            String r1 = word.substring(5);
            String r2 = "";
            for (int i = 1; i < r1.length(); i++) {
                if (!isVowel(r1.charAt(i)) && isVowel(r1.charAt(i - 1))) {
                    r2 = r1.substring(i + 1);
                    break;
                }
            }
            return new String[]{r1, r2};
        }
        if (word.startsWith("commun")) {
            String r1 = word.substring(6);
            String r2 = "";
            for (int i = 1; i < r1.length(); i++) {
                if (!isVowel(r1.charAt(i)) && isVowel(r1.charAt(i - 1))) {
                    r2 = r1.substring(i + 1);
                    break;
                }
            }
            return new String[]{r1, r2};
        }
        String r1 = "", r2 = "";
        for (int i = 1; i < word.length(); i++) {
            if (!isVowel(word.charAt(i)) && isVowel(word.charAt(i - 1))) {
                r1 = word.substring(i + 1);
                break;
            }
        }
        for (int i = 1; i < r1.length(); i++) {
            if (!isVowel(r1.charAt(i)) && isVowel(r1.charAt(i - 1))) {
                r2 = r1.substring(i + 1);
                break;
            }
        }
        return new String[]{r1, r2};
    }

    public String stem(String word) {
        if (word == null) return "";
        if (!"english".equals(language) && !"en".equals(language)) {
            return new PorterStemmer().stem(word);
        }
        String w = word.toLowerCase();
        if (STOPWORDS.contains(w) || w.length() <= 2) return w;
        String special = SPECIAL.get(w);
        if (special != null) return "earrings".equals(w) ? "earring" : special;

        w = w.replace('\u2019', '\'').replace('\u2018', '\'').replace('\u201b', '\'');
        if (w.startsWith("'")) w = w.substring(1);
        if (w.startsWith("y")) w = "Y" + w.substring(1);
        StringBuilder chars = new StringBuilder(w);
        for (int i = 1; i < chars.length(); i++) {
            if (isVowel(chars.charAt(i - 1)) && chars.charAt(i) == 'y') chars.setCharAt(i, 'Y');
        }
        w = chars.toString();

        String[] r = r1r2(w);
        String r1 = r[0], r2 = r[1];

        // STEP 0
        for (String suf : STEP0) {
            if (w.endsWith(suf)) {
                w = cut(w, suf.length()); r1 = cut(r1, suf.length()); r2 = cut(r2, suf.length());
                break;
            }
        }
        // STEP 1a
        for (String suf : STEP1A) {
            if (w.endsWith(suf)) {
                if (suf.equals("sses")) { w = cut(w, 2); r1 = cut(r1, 2); r2 = cut(r2, 2); }
                else if (suf.equals("ied") || suf.equals("ies")) {
                    int n = w.length() - suf.length() > 1 ? 2 : 1;
                    w = cut(w, n); r1 = cut(r1, n); r2 = cut(r2, n);
                } else if (suf.equals("s") && hasVowel(w.substring(0, Math.max(0, w.length() - 2)))) {
                    w = cut(w, 1); r1 = cut(r1, 1); r2 = cut(r2, 1);
                }
                break;
            }
        }
        // STEP 1b
        for (String suf : STEP1B) {
            if (w.endsWith(suf)) {
                if (suf.equals("eed") || suf.equals("eedly")) {
                    if (r1.endsWith(suf)) {
                        w = replaceSuffix(w, suf, "ee");
                        r1 = r1.length() >= suf.length() ? replaceSuffix(r1, suf, "ee") : "";
                        r2 = r2.length() >= suf.length() ? replaceSuffix(r2, suf, "ee") : "";
                    }
                } else if (hasVowel(w.substring(0, w.length() - suf.length()))) {
                    w = cut(w, suf.length()); r1 = cut(r1, suf.length()); r2 = cut(r2, suf.length());
                    if (w.endsWith("at") || w.endsWith("bl") || w.endsWith("iz")) {
                        w += "e"; r1 += "e";
                        if (w.length() > 5 || r1.length() >= 3) r2 += "e";
                    } else if (endsDoubleConsonant(w)) {
                        w = cut(w, 1); r1 = cut(r1, 1); r2 = cut(r2, 1);
                    } else if ((r1.isEmpty() && w.length() >= 3 && !isVowel(w.charAt(w.length()-1))
                                && "wxY".indexOf(w.charAt(w.length()-1)) < 0
                                && isVowel(w.charAt(w.length()-2)) && !isVowel(w.charAt(w.length()-3)))
                            || (r1.isEmpty() && w.length() == 2 && isVowel(w.charAt(0)) && !isVowel(w.charAt(1)))) {
                        w += "e";
                        if (!r1.isEmpty()) r1 += "e";
                        if (!r2.isEmpty()) r2 += "e";
                    }
                }
                break;
            }
        }
        // STEP 1c
        if (w.length() > 2 && (w.charAt(w.length()-1) == 'y' || w.charAt(w.length()-1) == 'Y')
                && !isVowel(w.charAt(w.length()-2))) {
            w = w.substring(0, w.length() - 1) + "i";
            r1 = r1.length() >= 1 ? r1.substring(0, r1.length() - 1) + "i" : "";
            r2 = r2.length() >= 1 ? r2.substring(0, r2.length() - 1) + "i" : "";
        }
        // STEP 2
        for (String suf : STEP2) {
            if (w.endsWith(suf)) {
                if (r1.endsWith(suf)) {
                    switch (suf) {
                        case "tional", "entli" -> { w = cut(w, 2); r1 = cut(r1, 2); r2 = cut(r2, 2); }
                        case "enci", "anci", "abli" -> {
                            w = cut(w, 1) + "e";
                            r1 = r1.length() >= 1 ? cut(r1, 1) + "e" : "";
                            r2 = r2.length() >= 1 ? cut(r2, 1) + "e" : "";
                        }
                        case "izer", "ization" -> { w = replaceSuffix(w, suf, "ize"); r1 = shrink(r1, suf, "ize"); r2 = shrink(r2, suf, "ize"); }
                        case "ational", "ation", "ator" -> {
                            w = replaceSuffix(w, suf, "ate"); r1 = shrink(r1, suf, "ate");
                            r2 = r2.length() >= suf.length() ? replaceSuffix(r2, suf, "ate") : "e";
                        }
                        case "alism", "aliti", "alli" -> { w = replaceSuffix(w, suf, "al"); r1 = shrink(r1, suf, "al"); r2 = shrink(r2, suf, "al"); }
                        case "fulness" -> { w = cut(w, 4); r1 = cut(r1, 4); r2 = cut(r2, 4); }
                        case "ousli", "ousness" -> { w = replaceSuffix(w, suf, "ous"); r1 = shrink(r1, suf, "ous"); r2 = shrink(r2, suf, "ous"); }
                        case "iveness", "iviti" -> {
                            w = replaceSuffix(w, suf, "ive"); r1 = shrink(r1, suf, "ive");
                            r2 = r2.length() >= suf.length() ? replaceSuffix(r2, suf, "ive") : "e";
                        }
                        case "biliti", "bli" -> { w = replaceSuffix(w, suf, "ble"); r1 = shrink(r1, suf, "ble"); r2 = shrink(r2, suf, "ble"); }
                        case "ogi" -> {
                            if (w.length() >= 4 && w.charAt(w.length() - 4) == 'l') {
                                w = cut(w, 1); r1 = cut(r1, 1); r2 = cut(r2, 1);
                            }
                        }
                        case "fulli", "lessli" -> { w = cut(w, 2); r1 = cut(r1, 2); r2 = cut(r2, 2); }
                        case "li" -> {
                            if (w.length() >= 3 && LI_ENDING.indexOf(w.charAt(w.length() - 3)) >= 0) {
                                w = cut(w, 2); r1 = cut(r1, 2); r2 = cut(r2, 2);
                            }
                        }
                        default -> {}
                    }
                }
                break;
            }
        }
        // STEP 3
        for (String suf : STEP3) {
            if (w.endsWith(suf)) {
                if (r1.endsWith(suf)) {
                    switch (suf) {
                        case "tional" -> { w = cut(w, 2); r1 = cut(r1, 2); r2 = cut(r2, 2); }
                        case "ational" -> { w = replaceSuffix(w, suf, "ate"); r1 = shrink(r1, suf, "ate"); r2 = shrink(r2, suf, "ate"); }
                        case "alize" -> { w = cut(w, 3); r1 = cut(r1, 3); r2 = cut(r2, 3); }
                        case "icate", "iciti", "ical" -> { w = replaceSuffix(w, suf, "ic"); r1 = shrink(r1, suf, "ic"); r2 = shrink(r2, suf, "ic"); }
                        case "ful", "ness" -> { w = cut(w, suf.length()); r1 = cut(r1, suf.length()); r2 = cut(r2, suf.length()); }
                        case "ative" -> {
                            if (r2.endsWith(suf)) { w = cut(w, 5); r1 = cut(r1, 5); r2 = cut(r2, 5); }
                        }
                        default -> {}
                    }
                }
                break;
            }
        }
        // STEP 4
        for (String suf : STEP4) {
            if (w.endsWith(suf)) {
                if (r2.endsWith(suf)) {
                    if (suf.equals("ion")) {
                        if (w.length() >= 4 && "st".indexOf(w.charAt(w.length() - 4)) >= 0) {
                            w = cut(w, 3); r1 = cut(r1, 3); r2 = cut(r2, 3);
                        }
                    } else {
                        w = cut(w, suf.length()); r1 = cut(r1, suf.length()); r2 = cut(r2, suf.length());
                    }
                }
                break;
            }
        }
        // STEP 5
        if (r2.endsWith("l") && w.length() >= 2 && w.charAt(w.length() - 2) == 'l') w = cut(w, 1);
        else if (r2.endsWith("e")) w = cut(w, 1);
        else if (r1.endsWith("e") && w.length() >= 4) {
            char c2 = w.charAt(w.length() - 2), c3 = w.charAt(w.length() - 3), c4 = w.charAt(w.length() - 4);
            if (isVowel(c2) || "wxY".indexOf(c2) >= 0 || !isVowel(c3) || isVowel(c4)) w = cut(w, 1);
        }
        return w.replace('Y', 'y');
    }

    private static String cut(String s, int n) { return s.length() <= n ? "" : s.substring(0, s.length() - n); }
    private static String shrink(String s, String suf, String repl) {
        return s.length() >= suf.length() ? replaceSuffix(s, suf, repl) : "";
    }
    private static boolean endsDoubleConsonant(String w) {
        if (w.length() < 2) return false;
        String tail = w.substring(w.length() - 2);
        for (String dc : DOUBLE_CONSONANTS) if (dc.equals(tail)) return true;
        return false;
    }
}
