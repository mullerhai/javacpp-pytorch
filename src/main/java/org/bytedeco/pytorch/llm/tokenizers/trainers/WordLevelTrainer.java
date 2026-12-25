package org.bytedeco.pytorch.llm.tokenizers.trainers;
import org.bytedeco.pytorch.llm.tokenizers.AddedToken;
import org.bytedeco.pytorch.llm.tokenizers.models.Model;
import java.util.*;
import java.util.function.Function;
/** 1:1 port of tokenizers-rs WordLevelTrainer: sort by count desc, then word asc; specials first; filter minFrequency; take vocabSize. */
public final class WordLevelTrainer implements Trainer {
  public long minFrequency=0; public int vocabSize=30000; public boolean showProgress=true;
  public List<AddedToken> specialTokens=new ArrayList<>();
  protected Map<String,Long> words=new LinkedHashMap<>(); private List<AddedToken> trained=null;
  public WordLevelTrainer(){}
  public static Builder builder(){return new Builder();}
  public static final class Builder{ final WordLevelTrainer t=new WordLevelTrainer();
    public Builder minFrequency(long v){t.minFrequency=v;return this;}
    public Builder vocabSize(int v){t.vocabSize=v;return this;}
    public Builder showProgress(boolean v){t.showProgress=v;return this;}
    public Builder specialTokens(List<AddedToken> v){t.specialTokens=new ArrayList<>(v);return this;}
    public Builder specialTokens(String... v){t.specialTokens=new ArrayList<>();for(String s:v)t.specialTokens.add(AddedToken.of(0,s,true));return this;}
    public WordLevelTrainer build(){return t;} }
  public boolean shouldShowProgress(){return showProgress;}
  public void feed(Iterable<String> seq, Function<String,List<String>> proc){ Map<String,Long> m=new LinkedHashMap<>(); for(String s:seq){if(s==null)continue; for(String w:proc.apply(s)) if(!w.isEmpty()) m.merge(w,1L,Long::sum);} words=m; }
  public void feedWordCounts(Map<String,Long> wc){words=new LinkedHashMap<>(wc);}
  public List<AddedToken> specialTokens(){return trained!=null?trained:List.copyOf(specialTokens);}
  public Model train(Model template){
    List<Map.Entry<String,Long>> ordered=new ArrayList<>(words.entrySet());
    ordered.sort((l,r)->{int c=Long.compare(r.getValue(),l.getValue()); return c!=0?c:l.getKey().compareTo(r.getKey());});
    LinkedHashMap<String,Integer> vocab=new LinkedHashMap<>();
    for(AddedToken t:specialTokens) if(!vocab.containsKey(t.content())) vocab.put(t.content(),vocab.size());
    for(var e:ordered){ if(vocab.size()>=vocabSize) break; if(e.getValue()>=minFrequency && !vocab.containsKey(e.getKey())) vocab.put(e.getKey(),vocab.size()); }
    String unk="[UNK]"; if(template instanceof Model.WordLevelModel wl) unk=wl.unkToken();
    else if(template!=null && template.getVocab()!=null && template.getVocab().containsKey("[UNK]")) unk="[UNK]";
    var res=new Model.WordLevelModel(vocab,unk);
    List<AddedToken> rs=new ArrayList<>(); for(AddedToken t:specialTokens){Integer id=vocab.get(t.content()); if(id!=null) rs.add(new AddedToken(id,t.content(),t.singleWord(),t.lstrip(),t.rstrip(),t.normalized(),t.special()));}
    trained=List.copyOf(rs); return res;
  }
  public Model.WordLevelModel doTrain(Map<String,Long> wc){feedWordCounts(wc); return (Model.WordLevelModel)train(null);}
}
