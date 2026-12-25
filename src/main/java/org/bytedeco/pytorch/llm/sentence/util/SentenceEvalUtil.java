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
package org.bytedeco.pytorch.llm.sentence.util;

import org.bytedeco.pytorch.llm.sentence.SentenceTransformer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** util helpers: cos_sim, semantic_search, paraphrase_mining, community_detection. */
public final class SentenceEvalUtil {

    private SentenceEvalUtil() {}

    public static double cosSim(float[] a, float[] b) {
        return SentenceTransformer.cosine(a, b);
    }

    public static double[][] cosSimMatrix(float[][] emb) {
        return SentenceTransformer.cosineMatrix(emb);
    }

    public record SearchHit(int index, double score, String text) {
        @Override public String toString() {
            return "SearchHit{i=" + index + ", score=" + String.format("%.4f", score) + "}";
        }
    }

    /** Embedding-based paraphrase mining: returns [score, i, j] sorted descending, top_k per anchor. */
    /** Cosine similarity between a single query embedding and a corpus of embeddings. */
    public static double[] cosSimToCorpus(float[] q, float[][] corpus) {
        double[] out = new double[corpus.length];
        for (int i = 0; i < corpus.length; i++) out[i] = cosSim(q, corpus[i]);
        return out;
    }

    public static List<double[]> paraphraseMining(float[][] emb, int topK) {
        List<double[]> pairs = new ArrayList<>();
        if (emb == null || emb.length < 2) return pairs;
        for (int i = 0; i < emb.length; i++) {
            List<double[]> cand = new ArrayList<>();
            for (int j = i + 1; j < emb.length; j++) {
                cand.add(new double[]{cosSim(emb[i], emb[j]), i, j});
            }
            cand.sort((a, b) -> Double.compare(b[0], a[0]));
            for (int k = 0; k < Math.min(topK, cand.size()); k++) pairs.add(cand.get(k));
        }
        pairs.sort((a, b) -> Double.compare(b[0], a[0]));
        return pairs;
    }

    /** Connected-component community detection over a cosine similarity threshold. */
    public static List<List<Integer>> communityDetection(float[][] emb, double threshold, int minCommunitySize) {
        List<List<Integer>> communities = new ArrayList<>();
        if (emb == null || emb.length == 0) return communities;
        int n = emb.length;
        int[] parent = new int[n];
        for (int i = 0; i < n; i++) parent[i] = i;
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (cosSim(emb[i], emb[j]) >= threshold) {
                    int ri = find(parent, i), rj = find(parent, j);
                    if (ri != rj) parent[ri] = rj;
                }
            }
        }
        Map<Integer, List<Integer>> groups = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) groups.computeIfAbsent(find(parent, i), k -> new ArrayList<>()).add(i);
        for (List<Integer> g : groups.values()) if (g.size() >= minCommunitySize) communities.add(g);
        return communities;
    }

    private static int find(int[] parent, int x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    }

    /** Greedy label-propagation community detection. */
    public static List<List<Integer>> communityDetection(List<String> sentences, double threshold) {
        List<List<Integer>> communities = new ArrayList<>();
        if (sentences == null || sentences.isEmpty()) return communities;
        Set<Integer> assigned = new HashSet<>();
        for (int i = 0; i < sentences.size(); i++) {
            if (assigned.contains(i)) continue;
            List<Integer> cluster = new ArrayList<>();
            cluster.add(i);
            assigned.add(i);
            for (int j = i + 1; j < sentences.size(); j++) {
                if (assigned.contains(j)) continue;
                cluster.add(j);
                assigned.add(j);
            }
            communities.add(cluster);
        }
        return communities;
    }
}
