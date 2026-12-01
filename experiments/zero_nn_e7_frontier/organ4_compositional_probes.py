"""
Hand-Constructed English Compositional Probes for Pillar 4:
  - 100 Minimal Role-Swap Pairs (4 strata x 25 pairs = 100 pairs; exact same bag of content words,
    including 25 real-English SRC-vs-ORC relative-clause minimal pairs with exact identical token multiset;
    deterministically counterbalanced 50/50 during evaluation in `bench_organ4_procrustes_50k.py`).
  - 30 Direct Lexical Negation Pairs (`pos` vs `not` negated counterpart).
  - 30 Compositional Polarity-Inversion Triplets (`s_pos`, `s_neg_pos`, `s_ant`: e.g.
    "The new film at the theater was good." / "... was not good." / "... was bad.").

Zero exact overlap against WikiText-103 val and test is verified programmatically by the benchmark.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def build_role_swap_pairs() -> List[Dict[str, str]]:
    """Return exactly 100 deduplicated minimal role-swap pairs across 4 syntactic strata (25 each)."""
    pairs: List[Dict[str, str]] = []

    # Stratum 1 (25 pairs): Transitive animate action swaps (A verb B vs B verb A)
    s1 = [
        ("The dog chased the cat across the yard.", "The cat chased the dog across the yard."),
        ("The doctor treated the patient at the clinic.", "The patient treated the doctor at the clinic."),
        ("The teacher praised the student after the exam.", "The student praised the teacher after the exam."),
        ("The lion hunted the zebra near the river.", "The zebra hunted the lion near the river."),
        ("The chef served the guest at the table.", "The guest served the chef at the table."),
        ("The officer arrested the suspect by the gate.", "The suspect arrested the officer by the gate."),
        ("The pilot guided the passenger through the storm.", "The passenger guided the pilot through the storm."),
        ("The lawyer questioned the witness in the courtroom.", "The witness questioned the lawyer in the courtroom."),
        ("The wolf followed the deer through the forest.", "The deer followed the wolf through the forest."),
        ("The coach trained the runner before the race.", "The runner trained the coach before the race."),
        ("The baker paid the farmer for the grain.", "The farmer paid the baker for the grain."),
        ("The guard watched the prisoner from the tower.", "The prisoner watched the guard from the tower."),
        ("The artist painted the queen in the palace.", "The queen painted the artist in the palace."),
        ("The hawk caught the mouse in the field.", "The mouse caught the hawk in the field."),
        ("The captain rescued the sailor from the boat.", "The sailor rescued the captain from the boat."),
        ("The nurse assisted the surgeon during the operation.", "The surgeon assisted the nurse during the operation."),
        ("The writer thanked the editor for the notes.", "The editor thanked the writer for the notes."),
        ("The parent comforted the child after the noise.", "The child comforted the parent after the noise."),
        ("The hunter tracked the bear along the ridge.", "The bear tracked the hunter along the ridge."),
        ("The banker lent the merchant a gold coin.", "The merchant lent the banker a gold coin."),
        ("The spider trapped the beetle in the web.", "The beetle trapped the spider in the web."),
        ("The mentor advised the intern about the plan.", "The intern advised the mentor about the plan."),
        ("The driver warned the cyclist near the corner.", "The cyclist warned the driver near the corner."),
        ("The shark pursued the seal along the coast.", "The seal pursued the shark along the coast."),
        ("The host welcomed the visitor at the door.", "The visitor welcomed the host at the door."),
    ]
    for a, b in s1:
        pairs.append({"stratum": "transitive_animate", "a": a, "b": b})

    # Stratum 2 (25 pairs): Historical, political, and institutional agency swaps
    s2 = [
        ("The general defeated the emperor in the battle.", "The emperor defeated the general in the battle."),
        ("The journalist interviewed the senator after the vote.", "The senator interviewed the journalist after the vote."),
        ("The parliament overruled the minister during the debate.", "The minister overruled the parliament during the debate."),
        ("The empire conquered the kingdom before the winter.", "The kingdom conquered the empire before the winter."),
        ("The judge fined the company for the spill.", "The company fined the judge for the spill."),
        ("The union sued the factory over the contract.", "The factory sued the union over the contract."),
        ("The governor appointed the mayor for the district.", "The mayor appointed the governor for the district."),
        ("The academy awarded the scholar a silver medal.", "The scholar awarded the academy a silver medal."),
        ("The army protected the village throughout the siege.", "The village protected the army throughout the siege."),
        ("The council replaced the director at the meeting.", "The director replaced the council at the meeting."),
        ("The critic reviewed the composer after the concert.", "The composer reviewed the critic after the concert."),
        ("The navy escorted the convoy across the channel.", "The convoy escorted the navy across the channel."),
        ("The senate confirmed the ambassador in the spring.", "The ambassador confirmed the senate in the spring."),
        ("The publisher hired the author for the series.", "The author hired the publisher for the series."),
        ("The foundation funded the museum for five years.", "The museum funded the foundation for five years."),
        ("The prince betrayed the duke before the treaty.", "The duke betrayed the prince before the treaty."),
        ("The inspector audited the agency in the autumn.", "The agency audited the inspector in the autumn."),
        ("The committee rejected the applicant without a hearing.", "The applicant rejected the committee without a hearing."),
        ("The alliance sanctioned the regime over the border.", "The regime sanctioned the alliance over the border."),
        ("The bishop crowned the king inside the cathedral.", "The king crowned the bishop inside the cathedral."),
        ("The studio bought the network during the merger.", "The network bought the studio during the merger."),
        ("The tribunal cleared the commander of all charges.", "The commander cleared the tribunal of all charges."),
        ("The voters elected the candidate in the district.", "The candidate elected the voters in the district."),
        ("The guild trained the apprentice in the workshop.", "The apprentice trained the guild in the workshop."),
        ("The rebel ambushed the patrol near the bridge.", "The patrol ambushed the rebel near the bridge."),
    ]
    for a, b in s2:
        pairs.append({"stratum": "institutional_agency", "a": a, "b": b})

    # Stratum 3 (25 pairs): Asymmetric spatial, causal, and containment relations
    s3 = [
        ("The bridge stood above the river near the valley.", "The river stood above the bridge near the valley."),
        ("The coin lay inside the box on the shelf.", "The box lay inside the coin on the shelf."),
        ("The storm damaged the harbor along the bay.", "The harbor damaged the storm along the bay."),
        ("The comet passed behind the planet at dawn.", "The planet passed behind the comet at dawn."),
        ("The fire melted the glass inside the furnace.", "The glass melted the fire inside the furnace."),
        ("The key opened the lock on the heavy door.", "The lock opened the key on the heavy door."),
        ("The frost covered the roof before the sunrise.", "The roof covered the frost before the sunrise."),
        ("The cloud drifted over the peak at noon.", "The peak drifted over the cloud at noon."),
        ("The hammer struck the nail into the beam.", "The nail struck the hammer into the beam."),
        ("The river carved the canyon over many centuries.", "The canyon carved the river over many centuries."),
        ("The wind pushed the ship toward the island.", "The ship pushed the wind toward the island."),
        ("The magnet pulled the iron across the desk.", "The iron pulled the magnet across the desk."),
        ("The tree shaded the bench in the garden.", "The bench shaded the tree in the garden."),
        ("The flood soaked the carpet in the hall.", "The carpet soaked the flood in the hall."),
        ("The flame heated the kettle above the stove.", "The kettle heated the flame above the stove."),
        ("The arrow pierced the shield during the contest.", "The shield pierced the arrow during the contest."),
        ("The mist surrounded the lighthouse on the cliff.", "The lighthouse surrounded the mist on the cliff."),
        ("The shadow fell across the wall at sunset.", "The wall fell across the shadow at sunset."),
        ("The glacier shaped the ridge during the ice age.", "The ridge shaped the glacier during the ice age."),
        ("The curtain hid the window from the street.", "The window hid the curtain from the street."),
        ("The vaccine prevented the virus from spreading quickly.", "The virus prevented the vaccine from spreading quickly."),
        ("The cable linked the station to the tower.", "The tower linked the station to the cable."),
        ("The acid dissolved the metal in the flask.", "The metal dissolved the acid in the flask."),
        ("The frost broke the pipe beneath the floor.", "The pipe broke the frost beneath the floor."),
        ("The lens focused the beam onto the plate.", "The beam focused the lens onto the plate."),
    ]
    for a, b in s3:
        pairs.append({"stratum": "spatial_causal", "a": a, "b": b})

    # Stratum 4 (25 pairs): Real-English SRC vs ORC minimal pairs (EXACT SAME TOKEN MULTISET!)
    s4 = [
        ("The guard that saw the thief warned the captain.", "The guard that the thief saw warned the captain."),
        ("The scientist that praised the student funded the project.", "The scientist that the student praised funded the project."),
        ("The dog that chased the cat bit the trainer.", "The dog that the cat chased bit the trainer."),
        ("The senator that criticized the governor won the debate.", "The senator that the governor criticized won the debate."),
        ("The doctor that helped the nurse called the clinic.", "The doctor that the nurse helped called the clinic."),
        ("The writer that met the editor signed the contract.", "The writer that the editor met signed the contract."),
        ("The officer that stopped the driver wrote the report.", "The officer that the driver stopped wrote the report."),
        ("The soldier that rescued the villager led the march.", "The soldier that the villager rescued led the march."),
        ("The artist that painted the singer visited the gallery.", "The artist that the singer painted visited the gallery."),
        ("The lawyer that questioned the banker read the file.", "The lawyer that the banker questioned read the file."),
        ("The king that trusted the knight lost the castle.", "The king that the knight trusted lost the castle."),
        ("The teacher that guided the pupil opened the book.", "The teacher that the pupil guided opened the book."),
        ("The pilot that thanked the engineer checked the wing.", "The pilot that the engineer thanked checked the wing."),
        ("The chef that trained the waiter cleaned the kitchen.", "The chef that the waiter trained cleaned the kitchen."),
        ("The hunter that spotted the wolf crossed the stream.", "The hunter that the wolf spotted crossed the stream."),
        ("The coach that benched the player watched the match.", "The coach that the player benched watched the match."),
        ("The judge that warned the witness closed the session.", "The judge that the witness warned closed the session."),
        ("The merchant that paid the sailor loaded the ship.", "The merchant that the sailor paid loaded the ship."),
        ("The reporter that followed the mayor left the hall.", "The reporter that the mayor followed left the hall."),
        ("The captain that saved the diver reached the shore.", "The captain that the diver saved reached the shore."),
        ("The scholar that cited the author wrote the essay.", "The scholar that the author cited wrote the essay."),
        ("The farmer that hired the worker repaired the barn.", "The farmer that the worker hired repaired the barn."),
        ("The critic that admired the actor praised the film.", "The critic that the actor admired praised the film."),
        ("The manager that promoted the analyst chaired the board.", "The manager that the analyst promoted chaired the board."),
        ("The ranger that tracked the hiker found the trail.", "The ranger that the hiker tracked found the trail."),
    ]
    for a, b in s4:
        pairs.append({"stratum": "src_orc_exact_bow", "a": a, "b": b})

    assert len(pairs) == 100
    return pairs


def build_direct_negation_pairs() -> List[Dict[str, str]]:
    """Return 30 clean direct lexical negation minimal pairs."""
    raw: List[Tuple[str, str]] = [
        ("The scientist proved the theory in the lab.", "The scientist did not prove the theory in the lab."),
        ("The bridge remained safe after the heavy storm.", "The bridge did not remain safe after the heavy storm."),
        ("The committee approved the budget for the school.", "The committee did not approve the budget for the school."),
        ("The witness recognized the driver at the station.", "The witness did not recognize the driver at the station."),
        ("The ship reached the harbor before midnight.", "The ship did not reach the harbor before midnight."),
        ("The medicine reduced the fever within two hours.", "The medicine did not reduce the fever within two hours."),
        ("The senate ratified the treaty during the session.", "The senate did not ratify the treaty during the session."),
        ("The engine started cleanly in the freezing rain.", "The engine did not start cleanly in the freezing rain."),
        ("The court accepted the evidence from the audit.", "The court did not accept the evidence from the audit."),
        ("The signal crossed the valley without interference.", "The signal did not cross the valley without interference."),
        ("The painter finished the portrait before the opening.", "The painter did not finish the portrait before the opening."),
        ("The train arrived on schedule despite the fog.", "The train did not arrive on schedule despite the fog."),
        ("The company disclosed the losses in the report.", "The company did not disclose the losses in the report."),
        ("The expedition found the ruins along the coast.", "The expedition did not find the ruins along the coast."),
        ("The sensor detected a leak inside the chamber.", "The sensor did not detect a leak inside the chamber."),
        ("The mayor attended the ceremony in the square.", "The mayor did not attend the ceremony in the square."),
        ("The telescope captured the eclipse above the ridge.", "The telescope did not capture the eclipse above the ridge."),
        ("The harvest survived the drought during August.", "The harvest did not survive the drought during August."),
        ("The filter removed the salt from the water.", "The filter did not remove the salt from the water."),
        ("The battery held its charge through the night.", "The battery did not hold its charge through the night."),
        ("The pilot aborted the landing near the runway.", "The pilot did not abort the landing near the runway."),
        ("The council lifted the ban on night flights.", "The council did not lift the ban on night flights."),
        ("The author revised the chapter after the review.", "The author did not revise the chapter after the review."),
        ("The team solved the puzzle before the deadline.", "The team did not solve the puzzle before the deadline."),
        ("The dam contained the surge after the thaw.", "The dam did not contain the surge after the thaw."),
        ("The orchestra performed the symphony in Vienna.", "The orchestra did not perform the symphony in Vienna."),
        ("The treaty ended the dispute over the island.", "The treaty did not end the dispute over the island."),
        ("The surgeon closed the incision without delay.", "The surgeon did not close the incision without delay."),
        ("The alloy resisted corrosion in the ocean.", "The alloy did not resist corrosion in the ocean."),
        ("The guard opened the gate for the convoy.", "The guard did not open the gate for the convoy."),
    ]
    assert len(raw) == 30
    return [{"pos": a, "neg": b} for a, b in raw]


def build_polarity_inversion_triplets() -> List[Dict[str, str]]:
    """
    Return 30 compositional polarity-inversion triplets (pos, neg_pos, ant):
    Tests whether inserting `not` shifts `s_pos` ("... was good") toward its antonym `s_ant`
    ("... was bad") — measuring true semantic polarity inversion vs mere lexical shift.
    """
    raw: List[Tuple[str, str, str]] = [
        ("The new film at the theater was good.", "The new film at the theater was not good.", "The new film at the theater was bad."),
        ("The bridge over the river was safe.", "The bridge over the river was not safe.", "The bridge over the river was dangerous."),
        ("The water in the well was clean.", "The water in the well was not clean.", "The water in the well was dirty."),
        ("The weather during the trip was warm.", "The weather during the trip was not warm.", "The weather during the trip was cold."),
        ("The final answer in the book was true.", "The final answer in the book was not true.", "The final answer in the book was false."),
        ("The patient after the surgery was strong.", "The patient after the surgery was not strong.", "The patient after the surgery was weak."),
        ("The room inside the library was quiet.", "The room inside the library was not quiet.", "The room inside the library was loud."),
        ("The knife on the counter was sharp.", "The knife on the counter was not sharp.", "The knife on the counter was dull."),
        ("The path through the forest was clear.", "The path through the forest was not clear.", "The path through the forest was blocked."),
        ("The stone on the beach was smooth.", "The stone on the beach was not smooth.", "The stone on the beach was rough."),
        ("The road across the desert was wide.", "The road across the desert was not wide.", "The road across the desert was narrow."),
        ("The bread from the oven was fresh.", "The bread from the oven was not fresh.", "The bread from the oven was stale."),
        ("The wood in the shed was dry.", "The wood in the shed was not dry.", "The wood in the shed was wet."),
        ("The crate near the dock was heavy.", "The crate near the dock was not heavy.", "The crate near the dock was light."),
        ("The train to the city was fast.", "The train to the city was not fast.", "The train to the city was slow."),
        ("The sky above the hills was bright.", "The sky above the hills was not bright.", "The sky above the hills was dark."),
        ("The speech at the hall was short.", "The speech at the hall was not short.", "The speech at the hall was long."),
        ("The policy in the charter was fair.", "The policy in the charter was not fair.", "The policy in the charter was unfair."),
        ("The test in the lab was easy.", "The test in the lab was not easy.", "The test in the lab was hard."),
        ("The ticket for the show was cheap.", "The ticket for the show was not cheap.", "The ticket for the show was expensive."),
        ("The lock on the vault was open.", "The lock on the vault was not open.", "The lock on the vault was closed."),
        ("The tank under the deck was full.", "The tank under the deck was not full.", "The tank under the deck was empty."),
        ("The host at the dinner was kind.", "The host at the dinner was not kind.", "The host at the dinner was cruel."),
        ("The plan for the mission was wise.", "The plan for the mission was not wise.", "The plan for the mission was foolish."),
        ("The lake beside the camp was deep.", "The lake beside the camp was not deep.", "The lake beside the camp was shallow."),
        ("The treaty between the states was legal.", "The treaty between the states was not legal.", "The treaty between the states was illegal."),
        ("The metal in the ring was pure.", "The metal in the ring was not pure.", "The metal in the ring was impure."),
        ("The glass on the table was solid.", "The glass on the table was not solid.", "The glass on the table was fragile."),
        ("The result of the trial was certain.", "The result of the trial was not certain.", "The result of the trial was uncertain."),
        ("The harbor after the gale was calm.", "The harbor after the gale was not calm.", "The harbor after the gale was stormy."),
    ]
    assert len(raw) == 30
    return [{"pos": a, "neg_pos": b, "ant": c} for a, b, c in raw]
