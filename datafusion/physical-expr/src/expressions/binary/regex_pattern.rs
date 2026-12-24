// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The pattern of `~`, `!~`, `~*` and `!~*`, compiled once for all batches.

use std::sync::{Arc, OnceLock};

use arrow::array::{ArrayAccessor, BooleanArray};
use arrow::error::ArrowError;
use datafusion_expr::Operator;
use regex_automata::util::{prefilter::Prefilter, syntax};
use regex_automata::{Input, MatchKind, meta};
use regex_syntax::hir::{Hir, HirKind, literal::Extractor};

use crate::PhysicalExpr;
use crate::expressions::Literal;

/// The most literals that [`Extractor`] lists by default.
const DEFAULT_LITERALS: usize = 250;

/// From this many plain phrases on, the regex library searches them by
/// Aho-Corasick alone, without a regex engine (`meta/literal.rs` there).
const LIBRARY_SEARCHES_PHRASES: usize = 3000;

/// The compiled pattern, made by the first batch and shared by the clones.
#[derive(Clone, Default)]
pub(crate) struct RegexPattern(Arc<OnceLock<Result<meta::Regex, String>>>);

impl RegexPattern {
    /// The holder for `op` against `right`, if that is a literal pattern.
    pub(super) fn of(op: Operator, right: &Arc<dyn PhysicalExpr>) -> Option<Self> {
        let is_regex = matches!(
            op,
            Operator::RegexMatch
                | Operator::RegexIMatch
                | Operator::RegexNotMatch
                | Operator::RegexNotIMatch
        );
        (is_regex && literal_pattern(right).is_some()).then(Self::default)
    }

    /// Which `values` match `pattern`, NULL for a NULL. The first call decides
    /// the pattern and the case flag; later ones have to pass the same.
    pub(super) fn matches<'a>(
        &self,
        values: impl ArrayAccessor<Item = &'a str>,
        pattern: &str,
        ignore_case: bool,
    ) -> Result<BooleanArray, ArrowError> {
        let regex = self
            .0
            .get_or_init(|| compile(pattern, ignore_case).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| ArrowError::ComputeError(e.clone()))?
            // Shares the automata but has its own cache, so that cores don't
            // wait for each other's.
            .clone();
        Ok(BooleanArray::from_unary(values, |value| {
            // The call that `regex::Regex::is_match` makes
            let input = Input::new(value).earliest(true);
            regex.search_half(&input).is_some()
        }))
    }
}

/// The pattern that `expr` is, if it is a string literal.
pub(super) fn literal_pattern(expr: &Arc<dyn PhysicalExpr>) -> Option<&str> {
    expr.downcast_ref::<Literal>()?
        .value()
        .try_as_str()
        .flatten()
}

/// Compiles `pattern` with the options and limits of `regex::Regex::new`, so
/// that it accepts and matches the same.
fn compile(
    pattern: &str,
    ignore_case: bool,
) -> Result<meta::Regex, Box<dyn std::error::Error>> {
    let flag = if ignore_case { "(?i)" } else { "" };
    let hir = syntax::parse(&format!("{flag}{pattern}"))?;
    let config = meta::Config::new()
        .match_kind(MatchKind::LeftmostFirst)
        .utf8_empty(true)
        .nfa_size_limit(Some(10 * (1 << 20)))
        .hybrid_cache_capacity(2 * (1 << 20));
    let build = |config| meta::Builder::new().configure(config).build_from_hir(&hir);
    // First without the phrases: a pattern over the limits is refused before
    // the time to list its phrases is spent.
    let regex = build(config.clone())?;
    Ok(match phrase_prefilter(&hir) {
        Some(prefilter) => build(config.prefilter(Some(prefilter))).unwrap_or(regex),
        None => regex,
    })
}

/// A search for the phrases of a list that is too long for the regex library's
/// own: past its limit it searches for beginnings of a few bytes, or for none.
///
/// The regex engine still decides every match, so all that has to hold is that
/// each match starts with one of the phrases. The extractor guarantees it, or
/// it returns no list.
fn phrase_prefilter(hir: &Hir) -> Option<Prefilter> {
    let phrases = largest_alternation(hir);
    if phrases <= DEFAULT_LITERALS {
        return None;
    }
    let properties = hir.properties();
    if phrases >= LIBRARY_SEARCHES_PHRASES && properties.is_alternation_literal() {
        return None;
    }
    let found = Extractor::new().limit_total(phrases).extract(hir);
    // The library searches for a common beginning by SIMD.
    if found
        .longest_common_prefix()
        .is_some_and(|prefix| prefix.len() >= 4)
    {
        return None;
    }
    let literals = found.literals()?;
    // Shorter ones are found nearly everywhere and save nothing.
    if literals.iter().any(|literal| literal.len() < 3) {
        return None;
    }
    Prefilter::new(MatchKind::LeftmostFirst, literals)
}

/// The number of branches of the largest alternation in `hir`.
fn largest_alternation(hir: &Hir) -> usize {
    let largest = |hirs: &[Hir]| hirs.iter().map(largest_alternation).max().unwrap_or(0);
    match hir.kind() {
        HirKind::Alternation(branches) => branches.len().max(largest(branches)),
        HirKind::Concat(parts) => largest(parts),
        HirKind::Repetition(repetition) => largest_alternation(&repetition.sub),
        HirKind::Capture(capture) => largest_alternation(&capture.sub),
        HirKind::Empty | HirKind::Literal(_) | HirKind::Class(_) | HirKind::Look(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expressions::{BinaryExpr, col, lit};
    use arrow::array::{Array, ArrayRef, RecordBatch, StringArray};
    use arrow::compute::cast;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::Result;
    use datafusion_common::cast::as_boolean_array;
    use rand::prelude::*;
    use rand::rngs::StdRng;

    const LETTERS: [char; 14] = [
        'a', 'b', 'c', 'e', 'i', 'k', 'l', 'n', 'o', 's', 't', 'é', 'ß', 'ж',
    ];

    fn word(rng: &mut StdRng, letters: usize) -> String {
        (0..letters)
            .map(|_| *LETTERS.choose(rng).unwrap())
            .collect()
    }

    /// Patterns around lists that are too long for the regex library's own
    /// phrase search, and a few others.
    fn patterns(rng: &mut StdRng, phrases: &[String], long: &str) -> Vec<String> {
        let list = phrases.join("|");
        // Sorted, with few beginnings, and with a common one
        let mut sorted = phrases
            .iter()
            .map(|p| format!("{}ж{p}", p.chars().next().unwrap()))
            .collect::<Vec<_>>();
        sorted.sort();
        let nested = phrases
            .iter()
            .map(|p| format!("{p}(?:{}|[0-9]+)?", word(rng, 2)))
            .collect::<Vec<_>>()
            .join("|");
        vec![
            list.clone(),
            sorted.join("|"),
            format!(r"{}|\b(sam{})", sorted.join("|"), phrases.join("|sam")),
            format!("samwise({list})?"),
            format!(r"\b({list})\b"),
            format!("^({list})"),
            format!("({list})$"),
            format!("sam|samwise|{list}"),
            format!("samwise|sam|{list}"),
            format!("{list}|{long}"),
            format!(r"({list}|{long})\b"),
            // Matches everything
            format!("{list}|"),
            format!("(?i){list}"),
            format!("(?i:{list})x?"),
            format!("(?x) {} # a comment", phrases.join(" | ")),
            // Phrases too short to search for
            format!("{list}|k|st"),
            nested,
            // No long list
            phrases[..20].join("|"),
            r"\bsam".to_string(),
            String::new(),
        ]
    }

    /// Texts of phrases, whole, cut and altered, between letters, non-ASCII
    /// letters, separators and nothing.
    fn texts(rng: &mut StdRng, phrases: &[String], long: &str) -> Vec<Option<String>> {
        let text = |rng: &mut StdRng| {
            let mut text = String::new();
            for _ in 0..rng.random_range(0..4) {
                let phrase = match rng.random_range(0..10) {
                    0 => long,
                    1 => "samwise",
                    2 => "sam",
                    _ => phrases.choose(rng).unwrap().as_str(),
                };
                let length = phrase.chars().count();
                match rng.random_range(0..5) {
                    0 => text.extend(phrase.chars().take(length - 1)),
                    1 => text.push_str(&phrase.to_uppercase()),
                    2 => text.push_str(&word(rng, length)),
                    _ => text.push_str(phrase),
                }
                text.push_str(["", " ", "-", "7", "a", "é", "\n"].choose(rng).unwrap());
            }
            text
        };
        (0..400)
            .map(|_| rng.random_bool(0.9).then(|| text(rng)))
            .collect()
    }

    fn check(expr: &Arc<dyn PhysicalExpr>, array: &ArrayRef, expected: &BooleanArray) {
        let field = Field::new("a", array.data_type().clone(), true);
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema, vec![Arc::clone(array)]).unwrap();
        // Two batches: one that compiles the pattern and one that finds it
        let half = batch.num_rows() / 2;
        for (from, rows) in [(0, half), (half, batch.num_rows() - half)] {
            let result = expr.evaluate(&batch.slice(from, rows)).unwrap();
            let result = result.into_array(rows).unwrap();
            assert_eq!(
                as_boolean_array(&result).unwrap(),
                &expected.slice(from, rows),
                "{} {expr}",
                array.data_type()
            );
        }
    }

    /// Whatever is kept from batch to batch and however long lists are
    /// searched, the rows are those of the plain `regex` crate.
    #[test]
    fn literal_patterns_match_as_the_regex_crate() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(11146);
        let types = [
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Utf8View,
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        ];
        let schema = Schema::new(vec![Field::new("a", DataType::Utf8, true)]);
        // 300 and 600: the library searches up to 500 by another automaton
        for count in [300, 600] {
            let phrases: Vec<_> = (0..count)
                .map(|_| {
                    let letters = rng.random_range(4..9);
                    word(&mut rng, letters)
                })
                .collect();
            // Longer than the 100 bytes that are kept of a phrase
            let long = word(&mut rng, 120);
            let texts = texts(&mut rng, &phrases, &long);
            let strings: ArrayRef = Arc::new(StringArray::from(texts.clone()));
            let patterns = patterns(&mut rng, &phrases, &long);

            for (op, ignore_case, negated) in [
                (Operator::RegexMatch, false, false),
                (Operator::RegexNotMatch, false, true),
                (Operator::RegexIMatch, true, false),
                (Operator::RegexNotIMatch, true, true),
            ] {
                let mut expr: Arc<dyn PhysicalExpr> =
                    Arc::new(BinaryExpr::new(col("a", &schema)?, op, lit("another")));
                for (i, pattern) in patterns.iter().enumerate() {
                    let flag = if ignore_case { "(?i)" } else { "" };
                    let regex = regex::Regex::new(&format!("{flag}{pattern}")).unwrap();
                    let expected: BooleanArray = texts
                        .iter()
                        .map(|t| t.as_ref().map(|t| regex.is_match(t) != negated))
                        .collect();
                    // The same expression with another pattern, then with the
                    // same pattern
                    for _ in 0..2 {
                        let children = vec![col("a", &schema)?, lit(pattern.as_str())];
                        expr = expr.with_new_children(children)?;
                        let array = cast(&strings, &types[i % types.len()])?;
                        check(&expr, &array, &expected);
                    }
                }
            }
        }
        Ok(())
    }
}
