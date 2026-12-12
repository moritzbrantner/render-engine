#[path = "support/lod_piece.rs"]
mod lod_piece;

use render_engine_kits::{
    Files, FromFn, Kit,
    lod::{LodChain, LodView, Tier},
};
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn kit(count: usize) -> Kit<impl Files> {
    let mut assets = vec![json!({"key":"rock","variant":"default","path":"rock.gltf",
                                "attachments":[{"name":"rock-descriptor","mediaType":"application/json","path":"rock.json"}]})];
    assets.extend(
        (0..count).map(|i| json!({"key":"rock","variant":format!("b{i}"),"path":"b.gltf"})),
    );
    let manifest = json!({"assets":assets}).to_string();
    let descriptor = json!({"assets":[lod_piece::piece(count)]}).to_string();
    Kit::open(FromFn(move |path: &str| match path {
        "manifest.json" => Some(manifest.as_bytes().to_vec()),
        "rock.json" => Some(descriptor.as_bytes().to_vec()),
        _ => None,
    }))
    .unwrap()
}

fn median_ns(repeats: usize, mut run: impl FnMut(usize)) -> f64 {
    let mut trials = Vec::new();
    for trial in 0..15 {
        let start = Instant::now();
        for i in 0..repeats {
            run(i);
        }
        if trial >= 4 {
            trials.push(start.elapsed().as_secs_f64() * 1e9 / repeats as f64);
        }
    }
    trials.sort_by(f64::total_cmp);
    trials[trials.len() / 2]
}

fn select(chain: &LodChain, view: LodView, i: usize) -> Option<usize> {
    chain.select(black_box((i % (2 * chain.levels.len())) as f32), view)
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_lod_queries() {
    for count in [4, 32, 256] {
        let kit = kit(count);
        let chain = kit.lod_chain("rock").unwrap();
        assert_eq!(
            chain.levels.last().unwrap().baked,
            Some(format!("b{}", count - 1))
        );
        let tier = Tier::from_name("mid").unwrap();
        let view = LodView::reference(&chain.policy, tier);
        assert!(chain.policy.resolution(tier)[1] > 0);
        let eligible = chain.tier_levels(tier);
        for &(level, end) in &chain.switches(view) {
            assert_eq!(end, chain.end(level, view));
            assert!(chain.start(level, view).is_some());
        }
        assert_eq!(chain.select(0.0, view), eligible.first().copied());
        assert!(chain.screen_size(1.0, view) > 0.0);
        let prepare = median_ns(2048 / count, |_| {
            black_box(kit.lod_chain(black_box("rock")).unwrap());
        });
        let switches = median_ns(65536 / count, |_| {
            black_box(chain.switches(black_box(view)));
        });
        let select = median_ns(16384, |i| {
            black_box(select(&chain, view, i));
        });
        let bounds = median_ns(16384, |i| {
            let level = black_box(eligible[i % eligible.len()]);
            black_box((chain.start(level, view), chain.end(level, view)));
        });
        println!(
            "levels={count} prepare_ns={prepare:.1} switches_ns={switches:.1} select_ns={select:.1} bounds_ns={bounds:.1}"
        );
    }
}
