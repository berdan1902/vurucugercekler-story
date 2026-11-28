# Vurucu Gerçekler — gece ayet story üretimi

Bu depo @vurucugercekler Instagram sayfasının günlük ayet storylerini üretir ve barındırır.
Her akşam bir oturum: bir ayet videosu üretir, `videos/` içine koyar, push eder ve Buffer'da
**aynı gün 22:00 (Europe/Istanbul)** için story olarak zamanlar.

## Format (kullanıcının kuralları)
- 1080×1920 dikey story, hedef ~15 sn (kısa ayetler; uzun olanlar 20–25 sn'ye çıkabilir).
- **Bekleme yok:** ayet 0,35. saniyede başlar. Önce Arapça okunuş, hemen ardından Türkçe meal, sonra kısa logo kapanışı.
- Lacivert/siyah gece, altın ışık, Arapça hat (AmiriQuran), kelime kelime senkron altyazı.
- Ses: ElevenLabs, ses **Ergun Kalbak** (voice_id `0DihkedLJYKoWg7H1u4d`), model `eleven_v4`, `generations_count: 1`.
  ElevenLabs yalnızca ses için kullanılır; görseller/müzik `pipeline/story.py` ile yerelde üretilir (kredi harcamaz).
- Yankı minimum, ses net ve önde, hızlandırma yok.
- Metinler `pipeline/data/quran.json`'dan gelir (Tanzil Uthmani metin + Diyanet Vakfı meali). Ayet metnini ASLA ezberden yazma.

## Gece akışı
1. Bugünün tarihi (Europe/Istanbul) için `pipeline/posted.json`'da kayıt varsa → Buffer'da o gün 22:00 gönderisi
   var mı kontrol et; varsa hiçbir şey yapma, bitir.
2. `pipeline/queue.json`'da `posted.json`'da olmayan ilk `ref`'i al (motif de oradan).
   Makam: `["saba","hicaz","ussak","kurdi","rast"][gün_sırası % 5]` — her gün farklı olsun.
3. `python3 pipeline/story.py text REF` → AR ve TR metinleri.
4. ElevenLabs `creative_generate_speech` (iki ayrı çağrı, tekrar deneme yok — her çağrı kredi harcar):
   - Arapça prompt: `[slowly, reverent, deep calm voice] ` + AR
   - Türkçe prompt: `[deep, calm, mysterious, unhurried] ` + TR
   `creative_get_generations` ile tamamlanınca `full_res_url`'i curl ile indir (ar.mp3, tr.mp3).
5. Önce kareleri kontrol et:
   `python3 pipeline/story.py build REF ar.mp3 tr.mp3 /tmp/out.mp4 --motif M --maqam Q --stills-only`
   → `/tmp/out.mp4.work/stills.jpg`'ye bak (Read). Yazı taşması/çakışma varsa düzelt.
6. Tam render: aynı komut `--stills-only` olmadan (~1–2 dk). Çıktı süresini kontrol et.
7. `videos/YYYY-MM-DD_<sure>-<ayet>.mp4` olarak kopyala, `posted.json`'a `{date, ref, file}` ekle,
   commit + `git -c push.negotiate=true push origin HEAD`.
8. `https://raw.githubusercontent.com/berdan1902/vurucugercekler-story/main/videos/<dosya>` 200 dönüyor mu kontrol et.
9. Buffer `create_post`:
   - channelId `6b0b5f398541f09ecbdae2a9` (vurucugercekler, Instagram business)
   - schedulingType `automatic`, mode `customScheduled`, dueAt `YYYY-MM-DDT22:00:00+03:00`
   - metadata `{"instagram": {"type": "story", "shouldShareToFeed": false}}`
   - assets `[{"video": {"url": RAW_URL}}]`, text: `<Sure> Suresi, <ayet>. Ayet`
   - Asla `shareNow` kullanma. Saat 22:00 geçmişse paylaşma; kullanıcıya bildir.
10. Kuyrukta 5'ten az ayet kalırsa: kısa, etkileyici ayetleri (`quran.json`'dan doğrulayarak) kuyruğa ekle.

Bir adım başarısız olursa yarım iş yayınlama; neyin başarısız olduğunu raporla.

## Motifler
`bloom` (filiz→çiçek), `stars` (galaksi + takımyıldız), `waves` (deniz + ay), `dawn` (doğan güneş),
`hourglass` (kum saati). Ayetin konusuna uyanı seç; art arda aynı motifi kullanma.
