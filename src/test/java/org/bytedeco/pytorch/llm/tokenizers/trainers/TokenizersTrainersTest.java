package org.bytedeco.pytorch.llm.tokenizers.trainers;

import org.bytedeco.pytorch.llm.tokenizers.AddedToken;
import org.bytedeco.pytorch.llm.tokenizers.models.BpeModel;
import org.bytedeco.pytorch.llm.tokenizers.models.Model;
import org.bytedeco.pytorch.llm.tokenizers.models.UnigramModel;
import org.bytedeco.pytorch.llm.tokenizers.models.WordPieceModel;
import org.junit.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * Golden tests ported 1-to-1 from tokenizers-rs trainer unit tests
 * (bpe/trainer.rs::test_train, wordlevel/trainer.rs::test_train,
 * unigram/trainer.rs::test_unigram_chars / test_unk_token).
 */
public class TokenizersTrainersTest {

    @Test
    public void bpeTrainerMatchesRustTest() {
        Map<String, Long> wc = new LinkedHashMap<>();
        wc.put("roses", 1L); wc.put("are", 2L); wc.put("red", 1L); wc.put("voilets", 1L);
        wc.put("blue", 1L); wc.put("BERT", 1L); wc.put("is", 2L); wc.put("big", 1L);
        wc.put("and", 1L); wc.put("so", 1L); wc.put("GPT-2", 1L);
        BpeTrainer trainer = BpeTrainer.builder().showProgress(false).minFrequency(2).build();
        BpeModel model = trainer.doTrain(wc);

        Map<String, Integer> expected = new LinkedHashMap<>();
        String[] toks = {"-", "2", "B", "E", "G", "P", "R", "T", "a", "b", "d", "e", "g", "i", "l",
                "n", "o", "r", "s", "t", "u", "v", "re", "are", "is"};
        for (int i = 0; i < toks.length; i++) expected.put(toks[i], i);
        assertEquals(expected, model.getVocab());
    }

    @Test
    public void wordLevelTrainerMatchesRustTest() {
        Map<String, Long> wc = new LinkedHashMap<>();
        wc.put("the", 25L); wc.put("roses", 22L); wc.put("are", 24L);
        wc.put("red", 12L); wc.put("voilets", 10L); wc.put("blue", 16L);

        Model.WordLevelModel m1 = WordLevelTrainer.builder().vocabSize(5).build().doTrain(wc);
        assertEquals(Map.of("the", 0, "are", 1, "roses", 2, "blue", 3, "red", 4), m1.getVocab());

        Model.WordLevelModel m2 = WordLevelTrainer.builder().vocabSize(5).minFrequency(15).build().doTrain(wc);
        assertEquals(Map.of("the", 0, "are", 1, "roses", 2, "blue", 3), m2.getVocab());
    }

    @Test
    public void wordPieceTrainerDelegatesToBpeWithContinuationPrefix() {
        Map<String, Long> wc = new LinkedHashMap<>();
        wc.put("roses", 3L); wc.put("are", 3L); wc.put("red", 3L);
        WordPieceTrainer trainer = WordPieceTrainer.builder()
                .showProgress(false).minFrequency(2).vocabSize(100)
                .specialTokens(List.of(AddedToken.of(0, "[UNK]", true)))
                .build();
        WordPieceModel model = trainer.doTrain(wc);
        assertEquals("##", model.continuingSubwordPrefix());
        assertEquals("[UNK]", model.unkToken());
        assertEquals(Integer.valueOf(0), model.getVocab().get("[UNK]"));
        assertTrue(model.getVocab().containsKey("##e"));
        assertTrue(model.getVocab().containsKey("re"));
    }

    @Test
    public void unigramSeedMatchesRustTest() throws Exception {
        UnigramTrainer trainer = UnigramTrainer.builder().showProgress(false).build();
        Map<String, Long> wc = new LinkedHashMap<>();
        wc.put("This is a", 1L); wc.put("こんにちは友達", 1L);
        trainer.feedWordCounts(wc);

        // seed pieces via training internals (same inputs as Rust test_unigram_chars)
        java.lang.reflect.Method m = UnigramTrainer.class.getDeclaredMethod("makeSeedSentencePieces", List.class);
        m.setAccessible(true);
        Class<?> sentCls = Class.forName("org.bytedeco.pytorch.llm.tokenizers.trainers.UnigramTrainer$Sentence");
        var ctor = sentCls.getDeclaredConstructor(String.class, int.class);
        ctor.setAccessible(true);
        Object s1 = ctor.newInstance("This is a", 1);
        Object s2 = ctor.newInstance("こんにちは友達", 1);
        List<?> pieces = (List<?>) m.invoke(trainer, List.of(s1, s2));

        String[] expectedTokens = {"s", "i", " ", "達", "友", "ん", "は", "に", "ち", "こ", "h", "a", "T", "is ", "s "};
        double[] expectedScores = {-2.5649493574615367, -2.5649493574615367, -2.5649493574615367,
                -3.258096538021482, -3.258096538021482, -3.258096538021482, -3.258096538021482,
                -3.258096538021482, -3.258096538021482, -3.258096538021482, -3.258096538021482,
                -3.258096538021482, -3.258096538021482, -1.4663370687934272, -1.8718021769015916};
        assertEquals(expectedTokens.length, pieces.size());
        for (int i = 0; i < pieces.size(); i++) {
            Object p = pieces.get(i);
            var tok = p.getClass().getMethod("token"); tok.setAccessible(true);
            var scr = p.getClass().getMethod("score"); scr.setAccessible(true);
            assertEquals("seed[" + i + "]", expectedTokens[i], String.valueOf(tok.invoke(p)));
            assertEquals("seed score[" + i + "]", expectedScores[i], (Double) scr.invoke(p), 1e-9);
        }
    }

    @Test
    public void unigramUnkTokenHandlingMatchesRustTest() {
        // case 1: unk not among specials -> inserted at 0, unkId=0
        UnigramTrainer t1 = UnigramTrainer.builder().showProgress(false)
                .specialTokens(List.of(AddedToken.of(0, "[SEP]", true), AddedToken.of(0, "[CLS]", true)))
                .unkToken("[UNK]").build();
        t1.feedWordCounts(Map.of("The", 12L, "are", 11L));
        UnigramModel m1 = (UnigramModel) t1.train(null);
        assertEquals("[UNK]", m1.pieces().get(0).token());
        assertEquals("[SEP]", m1.pieces().get(1).token());
        assertEquals("[CLS]", m1.pieces().get(2).token());
        assertEquals(Integer.valueOf(0), m1.unkIdValue());

        // case 3: no unk token configured -> unkId null, first piece is "e"
        UnigramTrainer t3 = UnigramTrainer.builder().showProgress(false).build();
        t3.feedWordCounts(Map.of("The", 12L, "are", 11L));
        UnigramModel m3 = (UnigramModel) t3.train(null);
        assertEquals("e", m3.pieces().get(0).token());
        assertEquals(null, m3.unkIdValue());
    }
}
