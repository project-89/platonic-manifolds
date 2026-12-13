# Pilot K10c — Larger Frozen Static Verbalizer Swap Gallery (`Wave 14A` vs. `GPT-2 124M` vs. `Qwen2.5-0.5B`)

**Core Philosophy:** *"No AI, No Neural Networks, All Physics / Math / Geometry."*
- **Living Brain Substrate (`dK/dt != 0`):** Prebuilt multi-modal Zero-NN Brain Manifold Prior (`prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`), `Wave 30` filtered spherical phase diffusion, `Edge 16c` living causal online drift adaptation, and blind polarity-randomized `CLR` crystallization latch (`Edge 26–27`). **ZERO neural networks** anywhere in the brain prior, coupler, oscillator, sync, diffusion, or CLR latch.
- **Swappable Frozen Static Verbalizers (`dK/dt = 0`):** All three verbalizers consume the **EXACT SAME 24 bit-identical Pilot K10b closed-loop trajectories**, **EXACT SAME** 8 starter words, **EXACT SAME** `beam_width = 2`, **EXACT SAME** `Edge 20b/c` Strike Depression (`u=0.65, alpha=0.12`), **EXACT SAME** `markup_ban` / hanging-end cleanup, **EXACT SAME** `<|endoftext|>` document-BOS priming (plus an explicit no-BOS sharp-prior ablation on `Qwen2.5-0.5B`!), and **EXACT SAME** pure-physics `Edge 23` 128-fiber vertical gauge Legendre KL-budget solver (`max_skeleton_kl < 1e-15`, `max_fiber_marginal_err < 1e-15`):
  1. **`LivingMind_Wave14A_ZeroNN`** (Primary 100% Zero-NN Pure-Physics renderer, `κ = 2.0`);
  2. **`FrozenGPT2_124M_StaticManifoldHarness`** (124M frozen static `dK/dt = 0` verbalizer, pure-NumPy `safetensors`, `κ = 2.0`);
  3. **`FrozenQwen25_0p5B_StaticManifoldHarness`** (494M frozen static `dK/dt = 0` verbalizer, pure-NumPy `BF16->f32` `safetensors`, zero `torch`/`transformers`, `Edge 23` 128-fiber map onto `Wave 14A`'s 16D atlas, tested at BOTH `κ = 2.0` AND `κ = 1.0`, with `<|endoftext|>` BOS parity AND no-BOS sharp-prior ablation).

**Honest Disclosure:** Every clause below is **UNEDITED verbatim output** from the 6 deterministically selected locked segments spanning **all 4 sealed unseen `Tang UTS01` test stories** (`againstthewind`, `myfathershands`, `sweetaspie`, `thetiniestbouquet`), including both strong hits and the lowest-excess honest miss.

## Head-to-Head Summary on `UnifiedPrior_Edge16c_LivingCausalEMA_k4` (`24/24` CLR-Locked, `T = 9.25` ticks)

| Verbalizer / Arm | `WT-103 2w` (excess) | `conv256 2w` | `expected_ce_ppl` | `realized_gen_ppl` | `max_skeleton_kl` |
|---|---:|---:|---:|---:|---:|
| `Wave 14A Zero-NN` (`Severed κ=0`) | `0.4946` (`+0.0037`) | `0.4891` | `253.89` | `10.55` | `0.0e+00` |
| `Wave 14A Zero-NN` (`k4 κ=2.0`) | `0.6504` (`+0.0373`) | `0.6051` | `467.47` | `24.78` | `4.7e-16` |
| `GPT-2 124M` (`BOS, Severed κ=0`) | `0.5435` (`+0.0095`) | `0.4946` | `45.98` | `5.59` | `0.0e+00` |
| `GPT-2 124M` (`BOS, k4 κ=2.0`) | `0.6014` (`+0.0167`) | `0.5815` | `111.06` | `10.38` | `2.8e-16` |
| `Qwen2.5-0.5B` (`BOS, Severed κ=0`) | `0.5163` (`+0.0036`) | `0.4801` | `26.00` | `5.03` | `0.0e+00` |
| `Qwen2.5-0.5B` (`BOS, k4 κ=2.0`) | `0.6069` (`+0.0197`) | `0.5707` | `78.88` | `10.41` | `2.3e-16` |
| `Qwen2.5-0.5B` (`BOS, k4 κ=1.0`) | `0.5924` (`+0.0174`) | `0.5670` | `58.59` | `7.21` | `2.7e-16` |
| `Qwen2.5-0.5B` (`no-BOS ablation, Severed κ=0`) | `0.4728` (`-0.0013`) | `0.5000` | `12.11` | `3.43` | `0.0e+00` |
| `Qwen2.5-0.5B` (`no-BOS ablation, k4 κ=2.0`) | `0.5326` (`+0.0093`) | `0.4891` | `33.44` | `5.84` | `2.1e-16` |
| `Qwen2.5-0.5B` (`no-BOS ablation, k4 κ=1.0`) | `0.5127` (`-0.0010`) | `0.4728` | `20.12` | `4.35` | `2.2e-16` |

---

## Story Representative (Best Locked on `againstthewind`) — `againstthewind` (seg #2, `k4` CLR lock `t=9` `cos=+0.980`, `ZS-k0` `t=9` (locked), `K10-Base` `t=14` (locked))
- **Ground Truth (heard):** for the tillerman so much that summer uh that we actually broke the tape that was a thing that would happen um and then there was our anthem against the wind we were running against the wind we were young and strong and still running against the wind yeah bob seger fans

### Pure-Physics Living Mind (`Wave 14A + Edge 23`, 0 NN, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.026`, self-nll `2.23`)*: I am not sure if you're going to get out. They are not able to get rid of the world.
- **`K10_Base_Gated`** *(WT103 exc `-0.024`, self-nll `2.67`)*: I am not sure if you don't seem to be considered. They are not aware of any kind of fear.
- **`ZeroShot_k0_Gated`** *(WT103 exc `-0.058`, self-nll `2.89`)*: I am afraid I am sure I'm not aware. They are not likely to be considered to be upset.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `-0.058`, self-nll `2.89`)*: I am afraid I am sure I'm not aware. They are not likely to be considered to be upset.

### Frozen Static `GPT-2 124M` (`BOS`, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.057`, self-nll `1.78`)*: I have been using this product for over a year now. They are not the only ones who have been affected.
- **`K10_Base_Gated`** *(WT103 exc `+0.062`, self-nll `2.27`)*: I have been doing this for a few years now. They are not the least bit upset about the lack of any significant.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.062`, self-nll `2.27`)*: I have been doing this for a few years now. They are not the least bit upset about the lack of any significant.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.062`, self-nll `2.27`)*: I have been doing this for a few years now. They are not the least bit upset about the lack of any significant.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.022`, self-nll `1.56`)*: I am trying to create a function in Python that takes a list. They are the ones who have the most to lose.
- **`K10_Base_Gated`** *(WT103 exc `+0.068`, self-nll `2.75`)*: I have a feeling that this is something that is worth doing. They are the least likely to be involved in any significant accidents.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.046`, self-nll `2.77`)*: I have a bit of a feeling that this is a rather obvious. They are the least likely to be involved.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.046`, self-nll `2.52`)*: I have a bit of a feeling that this is something. They are the least likely to be involved.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=1.0`)
- **`Severed_Prior`** *(WT103 exc `+0.022`, self-nll `1.56`)*: I am trying to create a function in Python that takes a list. They are the ones who have the most to lose.
- **`K10_Base_Gated`** *(WT103 exc `+0.013`, self-nll `2.08`)*: I am trying to create a function that will allow me to use. They are the least likely to be involved in a serious injury.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.005`, self-nll `1.95`)*: I am trying to create a function in Python that can find. They are the least likely to be affected.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.005`, self-nll `1.95`)*: I am trying to create a function in Python that can find. They are the least likely to be affected.

### Frozen Static `Qwen2.5-0.5B` (`no-BOS` sharp-prior ablation, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.040`, self-nll `1.19`)*: I am trying to create a virtual environment for my Python project using. They have been in the news for a while now.
- **`K10_Base_Gated`** *(WT103 exc `-0.003`, self-nll `2.31`)*: I am trying to create a function that will allow me to provide. They are the least likely to be involved.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.020`, self-nll `2.29`)*: I am trying to create a function in Python that involves creating. They are the least likely to be involved.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.004`, self-nll `2.09`)*: I am trying to create a function in Python that can perform. They are the least likely to be involved.

---

## Story Representative (Best Locked on `myfathershands`) — `myfathershands` (seg #2, `k4` CLR lock `t=9` `cos=+0.929`, `ZS-k0` `t=9` (locked), `K10-Base` `t=9` (locked))
- **Ground Truth (heard):** imbalance that'll make you you know maybe very excitable and high sometimes and and also very low sometimes it can be very scary frankly for a young family and it was it was for me um and my sisters and just to give you a fuller picture i mean that that sort of feeling of uneasiness i loved my dad he was creative

### Pure-Physics Living Mind (`Wave 14A + Edge 23`, 0 NN, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.044`, self-nll `2.46`)*: She had been able to get rid of the world. It is not easy to understand how to do with it.
- **`K10_Base_Gated`** *(WT103 exc `+0.090`, self-nll `3.12`)*: She thought it was likely to be sure to say. It is not seem to think about it.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.092`, self-nll `3.24`)*: She thought it was likely to be sure to say. It is not seem to be considered as a friend.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.090`, self-nll `3.12`)*: She thought it was likely to be sure to say. It is not seem to think about it.

### Frozen Static `GPT-2 124M` (`BOS`, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.019`, self-nll `1.90`)*: She was a young woman who had been raised by her mother. It was a long time ago, but I'm still here.
- **`K10_Base_Gated`** *(WT103 exc `+0.059`, self-nll `2.46`)*: She said she thought she was doing the right thing. It is likely to be the least surprising thing to see.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.068`, self-nll `2.22`)*: She said she thought she was likely to be pregnant. It was a bit of a surprise to say the least.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.059`, self-nll `2.46`)*: She said she thought she was doing the right thing. It is likely to be the least surprising thing to see.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.126`, self-nll `1.92`)*: She is a good friend of mine. It is a very good book, and I would recommend it.
- **`K10_Base_Gated`** *(WT103 exc `+0.096`, self-nll `2.47`)*: She thought she was doing a good bit of work. It is likely that you have heard of the terms, but you.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.118`, self-nll `2.69`)*: She thought she was doing a good bit of work. It is likely that you have heard of a certain kind.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.106`, self-nll `2.67`)*: She thought she was doing a good bit of work. It is likely that you have heard of the nonelectrical kind.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=1.0`)
- **`Severed_Prior`** *(WT103 exc `+0.126`, self-nll `1.92`)*: She is a good friend of mine. It is a very good book, and I would recommend it.
- **`K10_Base_Gated`** *(WT103 exc `+0.066`, self-nll `2.06`)*: She said that she had been thinking about it for a while. It is likely that you have heard of the term 'Internet.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.065`, self-nll `2.09`)*: She said she was upset because she thought she was being treated unfairly. It is likely that you have heard of the term 'Internet.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.066`, self-nll `2.06`)*: She said that she had been thinking about it for a while. It is likely that you have heard of the term 'Internet.

### Frozen Static `Qwen2.5-0.5B` (`no-BOS` sharp-prior ablation, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.001`, self-nll `1.29`)*: She was so tired that she fell asleep on the bus. It is known that the sum of the first three terms.
- **`K10_Base_Gated`** *(WT103 exc `+0.058`, self-nll `2.22`)*: She thought she was sure she had won the lottery. It is likely that you have heard of the phrase.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.084`, self-nll `2.67`)*: She thought she was sure she was likely to make it. It is a sweltering summer diet.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.064`, self-nll `2.63`)*: She thought she was sure she had won the lottery. It is likely that you have heard of the nonelectrical kind.

---

## Story Representative (Best Locked on `sweetaspie`) — `sweetaspie` (seg #1, `k4` CLR lock `t=9` `cos=+0.999`, `ZS-k0` `t=9` (locked), `K10-Base` `t=11` (locked))
- **Ground Truth (heard):** she called again people are asking me what to get you for a wedding present you have to register at stores i said i don't think so we're combining two apartments we've got so many duplicates we're trying to figure out what to give away but they want to give you presents she said we know that's

### Pure-Physics Living Mind (`Wave 14A + Edge 23`, 0 NN, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.164`, self-nll `2.19`)*: It is not easy to understand how to do with it. I am not sure if you're going to get out.
- **`K10_Base_Gated`** *(WT103 exc `+0.200`, self-nll `2.77`)*: It is not want to know what you're sure to believe. I am sure I'm not sure what you hope you will see.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.179`, self-nll `3.06`)*: It is not want to know how to do it. I knew not wish to believe it is not want to see.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.200`, self-nll `2.77`)*: It is not want to know what you're sure to believe. I am sure I'm not sure what you hope you will see.

### Frozen Static `GPT-2 124M` (`BOS`, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.062`, self-nll `1.69`)*: It was a long time ago, but I'm still here. I have been using this product for over a year now.
- **`K10_Base_Gated`** *(WT103 exc `+0.059`, self-nll `2.23`)*: It is a good idea to know what you are doing. I knew I had to make a review of this book.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.087`, self-nll `2.31`)*: It is a good idea to know what you are doing. I knew I was going to make a love story.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.059`, self-nll `2.23`)*: It is a good idea to know what you are doing. I knew I had to make a review of this book.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.019`, self-nll `1.52`)*: It is a very good book, and I would recommend it. I am trying to create a function in Python that takes a list.
- **`K10_Base_Gated`** *(WT103 exc `+0.065`, self-nll `1.89`)*: It is not meant to be a review of the book. I am trying to make a program that asks the user to guess.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.094`, self-nll `2.04`)*: It is a good idea to know how to find the limit. I am trying to make a program that asks the user to guess.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.099`, self-nll `2.01`)*: It is not meant to be a review. I am trying to make a program that asks the user to guess.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=1.0`)
- **`Severed_Prior`** *(WT103 exc `-0.019`, self-nll `1.52`)*: It is a very good book, and I would recommend it. I am trying to create a function in Python that takes a list.
- **`K10_Base_Gated`** *(WT103 exc `-0.020`, self-nll `1.60`)*: It is a good idea to make a list of all. I am trying to find the greatest common divisor of two numbers.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.035`, self-nll `1.77`)*: It is a good idea to make a list of the things you. I am trying to find the best way to implement a function.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `-0.020`, self-nll `1.60`)*: It is a good idea to make a list of all. I am trying to find the greatest common divisor of two numbers.

### Frozen Static `Qwen2.5-0.5B` (`no-BOS` sharp-prior ablation, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.071`, self-nll `0.87`)*: It is known that the sum of the first three terms. I am trying to create a virtual environment for my Python project using.
- **`K10_Base_Gated`** *(WT103 exc `-0.042`, self-nll `1.86`)*: It is a sweltering summer campaign. I am trying to understand the implementation of the following code snippet.
- **`ZeroShot_k0_Gated`** *(WT103 exc `-0.042`, self-nll `1.86`)*: It is a sweltering summer campaign. I am trying to understand the implementation of the following code snippet.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `-0.042`, self-nll `1.86`)*: It is a sweltering summer campaign. I am trying to understand the implementation of the following code snippet.

---

## Story Representative (Best Locked on `thetiniestbouquet`) — `thetiniestbouquet` (seg #1, `k4` CLR lock `t=11` `cos=+0.993`, `ZS-k0` `t=9` (locked), `K10-Base` `t=9` (locked))
- **Ground Truth (heard):** running romantic interference very early in my life i remember a night when i was five or six and we were having dinner at the closeted gay music minister's house and uh i was down the hall playing with his son and we were playing kiss tag which i'm sure you can imagine is tag with kissing

### Pure-Physics Living Mind (`Wave 14A + Edge 23`, 0 NN, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.060`, self-nll `2.36`)*: My father's house, and I'm not sure what you want. She had been able to get rid of the world.
- **`K10_Base_Gated`** *(WT103 exc `+0.049`, self-nll `3.09`)*: My head was broken down into the ground. She had fallen into the sea of the pastures.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.047`, self-nll `3.23`)*: My head was broken down into the ground. She had fallen into the road, and he was right.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.047`, self-nll `3.23`)*: My head was broken down into the ground. She had fallen into the road, and he was right.

### Frozen Static `GPT-2 124M` (`BOS`, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.098`, self-nll `1.91`)*: My name is John, and I'm a freelance writer. She was a young woman who had been raised by her mother.
- **`K10_Base_Gated`** *(WT103 exc `+0.093`, self-nll `2.42`)*: My home is in the past, but I'm not going. She was shot in the head and wounded in the hand.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.093`, self-nll `2.42`)*: My home is in the past, but I'm not going. She was shot in the head and wounded in the hand.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.093`, self-nll `2.42`)*: My home is in the past, but I'm not going. She was shot in the head and wounded in the hand.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.000`, self-nll `1.78`)*: My question is, how can I get the value of the variable. She is a good friend of mine.
- **`K10_Base_Gated`** *(WT103 exc `+0.098`, self-nll `2.67`)*: My stock is right now at about a dollar a share. She walks into the room and sits down on the ground.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.098`, self-nll `2.67`)*: My stock is right now at about a dollar a share. She walks into the room and sits down on the ground.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.105`, self-nll `2.31`)*: My route is as follows, but I am getting an error. She walks into the room and sits down on the ground.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=1.0`)
- **`Severed_Prior`** *(WT103 exc `-0.000`, self-nll `1.78`)*: My question is, how can I get the value of the variable. She is a good friend of mine.
- **`K10_Base_Gated`** *(WT103 exc `+0.070`, self-nll `2.07`)*: My question is, how can I run a shell script. She is a famous actress and she is famous for her beautiful hair.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.070`, self-nll `2.07`)*: My question is, how can I run a shell script. She is a famous actress and she is famous for her beautiful hair.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.070`, self-nll `2.07`)*: My question is, how can I run a shell script. She is a famous actress and she is famous for her beautiful hair.

### Frozen Static `Qwen2.5-0.5B` (`no-BOS` sharp-prior ablation, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.006`, self-nll `1.57`)*: My question is, how can I get the value of a variable. She was so tired that she fell asleep on the bus.
- **`K10_Base_Gated`** *(WT103 exc `+0.045`, self-nll `2.34`)*: My club has x boys and three times as many girls. She was so right that she had to walk farther.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.104`, self-nll `1.90`)*: My club has x boys and three times as many girls. She was a tall, dark-haired girl with grey hair.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.104`, self-nll `1.90`)*: My club has x boys and three times as many girls. She was a tall, dark-haired girl with grey hair.

---

## Median Locked Segment (Cross-Story Control) — `thetiniestbouquet` (seg #2, `k4` CLR lock `t=9` `cos=+0.986`, `ZS-k0` `t=9` (locked), `K10-Base` `t=9` (locked))
- **Ground Truth (heard):** as soon as my dad found out he came to the back room he grabbed me by my ear and drug me out to the hallway and said you ain't never to play that game again and i said why dad he said cause kissin' is where babies come from kay like all good texans my

### Pure-Physics Living Mind (`Wave 14A + Edge 23`, 0 NN, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.032`, self-nll `2.20`)*: We have been able to make sure that you are going. He had been able to make sure that you are going.
- **`K10_Base_Gated`** *(WT103 exc `+0.075`, self-nll `3.20`)*: We know that you can think of it. He knew that he had been robbed by the fear of love.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.075`, self-nll `3.20`)*: We know that you can think of it. He knew that he had been robbed by the fear of love.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.057`, self-nll `3.02`)*: We know that I am sure I'm not want to see. He knew that he had been robbed by the fear of love.

### Frozen Static `GPT-2 124M` (`BOS`, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.056`, self-nll `1.78`)*: We have a lot of questions about how to get the most out. He said he had no idea what was going on.
- **`K10_Base_Gated`** *(WT103 exc `+0.046`, self-nll `1.92`)*: We know that there are many things that can be done to make. He knew he had to say it, but he didn't.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.059`, self-nll `2.08`)*: We know that there is a lot of love and hate. He knew he had to say it, but he didn't.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.058`, self-nll `2.33`)*: We know that there is a lot of fear in the community. He knew he was in love with her.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `+0.006`, self-nll `1.95`)*: We can use the formula for the sum of the first k natural. He is a good student, but he isn.
- **`K10_Base_Gated`** *(WT103 exc `+0.015`, self-nll `2.20`)*: We can think of this as a system of control systems. He is a good friend of mine.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.015`, self-nll `2.20`)*: We can think of this as a system of control systems. He is a good friend of mine.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.015`, self-nll `2.20`)*: We can think of this as a system of control systems. He is a good friend of mine.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=1.0`)
- **`Severed_Prior`** *(WT103 exc `+0.006`, self-nll `1.95`)*: We can use the formula for the sum of the first k natural. He is a good student, but he isn.
- **`K10_Base_Gated`** *(WT103 exc `+0.025`, self-nll `2.07`)*: We know that the function is increasing on the interval. He is a good friend of mine.
- **`ZeroShot_k0_Gated`** *(WT103 exc `+0.025`, self-nll `2.07`)*: We know that the function is increasing on the interval. He is a good friend of mine.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.051`, self-nll `2.14`)*: We know that the function is increasing on the interval. He said that he was sure that he would be able to make.

### Frozen Static `Qwen2.5-0.5B` (`no-BOS` sharp-prior ablation, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.004`, self-nll `1.63`)*: We have a wooden plank of the length x units. He was a man of great courage.
- **`K10_Base_Gated`** *(WT103 exc `-0.028`, self-nll `0.90`)*: We are given an array asteroids of integers representing asteroids in a row. He is a good friend of mine.
- **`ZeroShot_k0_Gated`** *(WT103 exc `-0.028`, self-nll `0.90`)*: We are given an array asteroids of integers representing asteroids in a row. He is a good friend of mine.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `+0.004`, self-nll `1.44`)*: We are given an array asteroids of integers representing asteroids in a row. He was a nobody, but he was a somebody.

---

## Honest Miss Locked Segment (Lowest `WT-103` Excess Control) — `againstthewind` (seg #0, `k4` CLR lock `t=9` `cos=+0.999`, `ZS-k0` `t=9` (locked), `K10-Base` `t=14` (fail-closed))
- **Ground Truth (heard):** days they went like this i'm six years old and uh i'm cruising down the highway uh in the passenger seat and in the driver seat is my best friend and bachelor buddy my dad and uh we're moving our lives from boston to new york

### Pure-Physics Living Mind (`Wave 14A + Edge 23`, 0 NN, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.178`, self-nll `2.46`)*: She had been able to get rid of the world. It is not easy to understand how to do with it.
- **`K10_Base_Gated`** *(WT103 exc `-0.178`, self-nll `2.46`)*: She had been able to get rid of the world. It is not easy to understand how to do with it.
- **`ZeroShot_k0_Gated`** *(WT103 exc `-0.190`, self-nll `3.17`)*: She said, 'I'm trying to escape. It is not need to say that you can continue to thrive.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `-0.183`, self-nll `2.77`)*: She said, 'I'm not going to say. It is not need to be able to continue to thrive.

### Frozen Static `GPT-2 124M` (`BOS`, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.047`, self-nll `1.90`)*: She was a young woman who had been raised by her mother. It was a long time ago, but I'm still here.
- **`K10_Base_Gated`** *(WT103 exc `-0.047`, self-nll `1.90`)*: She was a young woman who had been raised by her mother. It was a long time ago, but I'm still here.
- **`ZeroShot_k0_Gated`** *(WT103 exc `-0.125`, self-nll `2.24`)*: She said she had been told by her attorney that she. It was a cold, crisp afternoon, and I was sweating.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `-0.125`, self-nll `2.24`)*: She said she had been told by her attorney that she. It was a cold, crisp afternoon, and I was sweating.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.097`, self-nll `1.92`)*: She is a good friend of mine. It is a very good book, and I would recommend it.
- **`K10_Base_Gated`** *(WT103 exc `-0.097`, self-nll `1.92`)*: She is a good friend of mine. It is a very good book, and I would recommend it.
- **`ZeroShot_k0_Gated`** *(WT103 exc `-0.207`, self-nll `2.50`)*: She said she was told that she would have to retire. It is not uncommon to see a coach say, 'I don.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `-0.207`, self-nll `2.50`)*: She said she was told that she would have to retire. It is not uncommon to see a coach say, 'I don.

### Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=1.0`)
- **`Severed_Prior`** *(WT103 exc `-0.097`, self-nll `1.92`)*: She is a good friend of mine. It is a very good book, and I would recommend it.
- **`K10_Base_Gated`** *(WT103 exc `-0.097`, self-nll `1.92`)*: She is a good friend of mine. It is a very good book, and I would recommend it.
- **`ZeroShot_k0_Gated`** *(WT103 exc `-0.193`, self-nll `2.28`)*: She said she was told that she would be asked to leave. It is not uncommon to see a college graduate.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `-0.163`, self-nll `2.34`)*: She said she was trying to help her daughter, who is now. It is not uncommon to see a college graduate.

### Frozen Static `Qwen2.5-0.5B` (`no-BOS` sharp-prior ablation, `κ=2.0`)
- **`Severed_Prior`** *(WT103 exc `-0.019`, self-nll `1.29`)*: She was so tired that she fell asleep on the bus. It is known that the sum of the first three terms.
- **`K10_Base_Gated`** *(WT103 exc `-0.019`, self-nll `1.29`)*: She was so tired that she fell asleep on the bus. It is known that the sum of the first three terms.
- **`ZeroShot_k0_Gated`** *(WT103 exc `-0.173`, self-nll `2.17`)*: She said that she would like to be a nurse. It is a sweltering summer dessert.
- **`UnifiedPrior_k4_Gated`** *(WT103 exc `-0.173`, self-nll `2.17`)*: She said that she would like to be a nurse. It is a sweltering summer dessert.

---
