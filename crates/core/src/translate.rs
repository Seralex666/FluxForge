//! Prompt-Übersetzung (z. B. Deutsch → Englisch) mit einem Qwen-Sprachmodell.
//!
//! Hier liegt nur der Teil ohne Modell: Anweisung, LoRA-Tags herauslösen und wieder
//! anhängen, die Antwort aufräumen. Das Rechnen macht `fluxforge-engine`.

/// Systemanweisung an das Sprachmodell.
pub const INSTRUCTION: &str = "You translate prompts for an AI image generator into English. \
Translate the user's message into natural, fluent English and keep its meaning, level of detail \
and order. Keep names, numbers and units. Keep text in quotation marks that is meant to appear \
in the image exactly as written. Keep special syntax such as (word:1.2), [word], BREAK and line \
breaks unchanged. Parts that are already English stay as they are. Do not add, remove or explain \
anything. Reply with the English prompt only, without quotes, notes or a heading.";

/// Prompt in Text und LoRA-Tags zerlegen. Die Tags (`<lora:…>`) übersetzt das Modell nicht;
/// sie kommen danach unverändert wieder an den Text.
pub fn split_loras(prompt: &str) -> (String, Vec<String>) {
    let mut text = String::with_capacity(prompt.len());
    let mut tags = Vec::new();
    let mut rest = prompt;
    while let Some(i) = rest.find("<lora:") {
        let r = &rest[i..];
        let Some(j) = r.find('>') else { break };
        text.push_str(&rest[..i]);
        tags.push(r[..=j].to_string());
        rest = &r[j + 1..];
    }
    text.push_str(rest);
    (tidy_lines(&text), tags)
}

/// Übersetzten Text und LoRA-Tags wieder zusammensetzen.
pub fn join_loras(text: &str, tags: &[String]) -> String {
    let text = text.trim();
    match (text.is_empty(), tags.is_empty()) {
        (_, true) => text.to_string(),
        (true, false) => tags.join(" "),
        (false, false) => format!("{text} {}", tags.join(" ")),
    }
}

/// Antwort des Modells aufräumen: Denkblock, Einleitungen („Translation:“) und
/// umschließende Anführungszeichen entfernen, Leerraum je Zeile glätten.
pub fn clean_output(s: &str) -> String {
    let mut s = s.to_string();
    // Qwen3 mit Denkmodus: <think>…</think> vor der Antwort
    if let Some(end) = s.find("</think>") {
        s = s[end + "</think>".len()..].to_string();
    }
    s = s.replace("<think>", "");
    let mut t = s.trim();
    for p in [
        "English translation:",
        "English prompt:",
        "Translation:",
        "English:",
        "Prompt:",
    ] {
        if t.get(..p.len()).is_some_and(|h| h.eq_ignore_ascii_case(p)) {
            t = t[p.len()..].trim_start();
            break;
        }
    }
    let t = strip_quotes(t.trim());
    tidy_lines(t)
}

fn strip_quotes(t: &str) -> &str {
    for (a, b) in [("\"", "\""), ("“", "”"), ("„", "“"), ("'", "'")] {
        if t.len() > a.len() + b.len() && t.starts_with(a) && t.ends_with(b) {
            let inner = &t[a.len()..t.len() - b.len()];
            // Nur, wenn innen keine weiteren Anführungszeichen stehen („a "b" c“ bleibt).
            if !inner.contains(a) && !inner.contains(b) {
                return inner.trim();
            }
        }
    }
    t
}

/// Leerraum je Zeile zusammenfassen, leere Zeilen am Rand entfernen, Zeilenumbrüche
/// behalten (sie gliedern manche Prompts).
fn tidy_lines(s: &str) -> String {
    let lines: Vec<String> = s
        .lines()
        .map(|l| tidy_line(l).trim_end().to_string())
        .collect();
    let mut out = lines
        .join("\n")
        .trim_matches(|c: char| c == ',' || c.is_whitespace())
        .to_string();
    while out.contains("\n\n\n") {
        out = out.replace("\n\n\n", "\n\n");
    }
    out
}

/// Eine Zeile glätten: Leerraum zusammenfassen, kein Leerzeichen vor Kommas, keine
/// doppelten Kommas – aber nur außerhalb von Anführungszeichen. Text in `"…"` (Schrift
/// im Bild) bleibt Zeichen für Zeichen, wie er ist.
fn tidy_line(l: &str) -> String {
    let mut out = String::with_capacity(l.len());
    let mut quoted = false;
    let mut pending_space = false;
    for c in l.chars() {
        if quoted {
            out.push(c);
            if c == '"' {
                quoted = false;
            }
            continue;
        }
        if c.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if c == ',' {
            pending_space = false;
            if out.ends_with(',') {
                continue;
            }
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.push(c);
        if c == '"' {
            quoted = true;
        }
    }
    out
}

/// Obergrenze neuer Tokens für eine Eingabe mit `input_tokens` Tokens: Englisch braucht
/// meist weniger Tokens als Deutsch, dazu Reserve für kurze Texte.
pub fn max_new_tokens(input_tokens: usize) -> usize {
    (input_tokens * 2 + 48).clamp(64, 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loras_are_kept_out_and_put_back() {
        let (t, tags) =
            split_loras("eine Katze auf dem Sofa, <lora:fluffy:0.8> warmes Licht <lora:x>");
        assert_eq!(t, "eine Katze auf dem Sofa, warmes Licht");
        assert_eq!(tags, vec!["<lora:fluffy:0.8>", "<lora:x>"]);
        assert_eq!(
            join_loras("a cat on the sofa, warm light", &tags),
            "a cat on the sofa, warm light <lora:fluffy:0.8> <lora:x>"
        );
        assert_eq!(join_loras("", &tags), "<lora:fluffy:0.8> <lora:x>");
        assert_eq!(join_loras(" a cat ", &[]), "a cat");
    }

    #[test]
    fn unterminated_tag_stays_text() {
        let (t, tags) = split_loras("Hund <lora:abc");
        assert_eq!(t, "Hund <lora:abc");
        assert!(tags.is_empty());
    }

    #[test]
    fn line_breaks_survive() {
        let (t, _) = split_loras("Zeile  eins ,\n\n\n\nZeile zwei");
        assert_eq!(t, "Zeile eins,\n\nZeile zwei");
    }

    #[test]
    fn output_is_cleaned() {
        assert_eq!(clean_output("Translation: \"a red car\""), "a red car");
        assert_eq!(
            clean_output("<think>\n\n</think>\n\nA dog in the rain"),
            "A dog in the rain"
        );
        assert_eq!(clean_output("„ein Test“"), "ein Test");
        // Innere Anführungszeichen (Text im Bild) bleiben
        assert_eq!(
            clean_output("\"a sign that says \"OPEN\"\""),
            "\"a sign that says \"OPEN\"\""
        );
        assert_eq!(clean_output("english prompt:  a  cat"), "a cat");
    }

    #[test]
    fn quoted_text_stays_verbatim() {
        let (t, _) = split_loras("ein Schild  \"A  B,,C\" , Nacht <lora:x>");
        assert_eq!(t, "ein Schild \"A  B,,C\", Nacht");
        assert_eq!(
            clean_output("a sign  that says \"A  B,,C\" ,, at night"),
            "a sign that says \"A  B,,C\", at night"
        );
    }

    #[test]
    fn token_budget() {
        assert_eq!(max_new_tokens(0), 64);
        assert_eq!(max_new_tokens(100), 248);
        assert_eq!(max_new_tokens(5000), 1024);
    }
}
