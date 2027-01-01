//! A better order of a policy net's 2048 hidden units: groups of four that are active together, so that fewer groups
//! are active at all (policy-2048-long: 144 with the engine's own quick method, 112 with this).
//! usage: [UNITS=2048] regroup SECONDS TRAIN.bits OUT.order16 [TEST.bits...]
//! A .bits file has UNITS / 8 bytes a position: bit u % 8 of byte u / 8 says whether unit u (numbered as in the net file) has an
//! activation: `mcts_uci units` writes one. Then `order_file.py NET OUT.order16 ORDER` makes the engine's file
//! (gumbel-search/orders, listed in `ORDERS` in mcnet.rs; or `NET.order` beside the net). The order changes no result.
use std::io::Write;
#[allow(non_snake_case)] fn load(p:&str,max:usize,U:usize)->Vec<Vec<u64>>{ let d=std::fs::read(p).unwrap(); let n=d.len()/(U/8); let st=(n/max).max(1); let ids:Vec<usize>=(0..n).step_by(st).collect(); let mut on=vec![vec![0u64;ids.len().div_ceil(64)];U];
 for (i,&k) in ids.iter().enumerate(){ let r=&d[k*U/8..(k+1)*U/8]; for u in 0..U{ if r[u/8]>>(u%8)&1!=0 { on[u][i/64]|=1<<(i%64);} } } eprintln!("{p}: {} samples",ids.len()); on }
fn or4(on:&[Vec<u64>],g:&[usize])->u32{ (0..on[0].len()).map(|k|g.iter().fold(0,|a,&u|a|on[u][k]).count_ones()).sum() }
fn cost(on:&[Vec<u64>],o:&[usize],ns:usize,g:usize)->f64{ o.chunks(g).map(|c|or4(on,c) as f64).sum::<f64>()/ns as f64 }
#[allow(non_snake_case)] fn nsamp(p:&str,max:usize,U:usize)->usize{ let n=std::fs::metadata(p).unwrap().len() as usize/(U/8); let st=(n/max).max(1); n.div_ceil(st) }
#[allow(non_snake_case)] fn main(){ let a:Vec<String>=std::env::args().collect(); let U:usize=std::env::var("UNITS").map_or(2048,|u|u.parse().unwrap()); let secs:f64=a[1].parse().unwrap(); let m=20000;
 let on=load(&a[2],m,U); let ns=nsamp(&a[2],m,U); let tests:Vec<_>=a[4..].iter().map(|p|(p.clone(),load(p,4096,U),nsamp(p,4096,U))).collect();
 let dens=on.iter().map(|v|v.iter().map(|x|x.count_ones()).sum::<u32>() as f64).sum::<f64>()/ns as f64; println!("active units {dens:.0}");
 // greedy start
 let cnt:Vec<u32>=on.iter().map(|v|v.iter().map(|x|x.count_ones()).sum()).collect(); let mut left:Vec<usize>=(0..U).collect(); left.sort_by_key(|&u|std::cmp::Reverse(cnt[u])); let mut o=vec![];
 while !left.is_empty(){ let f=left.remove(0); o.push(f); let mut any=on[f].clone(); for _ in 0..3{ let i=(0..left.len()).min_by_key(|&i|2*any.iter().zip(&on[left[i]]).map(|(a,b)|(!a&b).count_ones()).sum::<u32>() as i32-cnt[left[i]] as i32).unwrap(); let u=left.remove(i); o.push(u); any.iter_mut().zip(&on[u]).for_each(|(a,b)|*a|=b);} }
 let rep=|n:&str,o:&[usize]|{ print!("{n}: train {:.1}",cost(&on,o,ns,4)); for (p,t,k) in &tests{print!("  {p} {:.1}",cost(t,o,*k,4));} println!(); };
 rep("greedy",&o);
 let mut s=88172645463325252u64; let mut r=move||{s^=s<<13;s^=s>>7;s^=s<<17;s};
 let t0=std::time::Instant::now(); let mut cur:Vec<u32>=o.chunks(4).map(|c|or4(&on,c)).collect(); let mut it=0u64; let mut temp=0.0;
 loop{ if it%1024==0{ let f=t0.elapsed().as_secs_f64()/secs; if f>=1.0{break;} temp=ns as f64*0.02*(1.0-f).powi(3); } it+=1;
  let (i,j)=((r()%U as u64) as usize,(r()%U as u64) as usize); let (a,b)=(i/4,j/4); if a==b{continue;}
  o.swap(i,j); let (x,y)=(or4(&on,&o[a*4..a*4+4]),or4(&on,&o[b*4..b*4+4])); let d=(x+y) as f64-(cur[a]+cur[b]) as f64;
  if d<=0.0||(r()%1000000) as f64/1e6<(-d/temp).exp(){cur[a]=x;cur[b]=y;}else{o.swap(i,j);} }
 rep(&format!("annealed {it}"),&o);
 let mut f=std::fs::File::create(&a[3]).unwrap(); for u in &o{f.write_all(&(*u as u16).to_le_bytes()).unwrap();} }
