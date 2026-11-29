# Recording script for the live demo

Record each line as a separate file and save it under the name shown, in `data/recordings/`.
Any format a phone produces works (m4a, mp3, ogg, wav). Then run `python scripts/import_recorded_calls.py`.

- **Caller lines:** urgent, a little out of breath, outdoors or near a fan or engine.
- **MRCC lines:** calm and clear, a quiet room.
- Speak numbers digit by digit, as written ("one three degrees one five minutes north").

## demo-01: Sagar Rani (capsizing)

- `demo-01_t00` **Caller:** Mayday, mayday, mayday! This is fishing boat Sagar Rani, Sagar Rani. Our boat is capsizing, water is coming in very fast! Position one three degrees one five minutes north, zero eight zero degrees three zero minutes east. Twelve persons on board. Please send help, over!
- `demo-01_t01` **MRCC officer:** Sagar Rani, this is MRCC Chennai. Received mayday. I read your position one three degrees one five minutes north, zero eight zero degrees three zero minutes east, twelve persons on board. Confirm, over.
- `demo-01_t02` **Caller:** Affirmative, affirmative! Some have life jackets, not all. Boat is going over, please hurry, over!

## demo-02: Ocean Pearl (fire, medical)

- `demo-02_t00` **Caller:** Mayday, mayday, mayday. This is motor vessel Ocean Pearl, Ocean Pearl. We have a fire in the engine room. Position one eight degrees five four minutes north, zero seven two degrees one two minutes east. Twenty two persons on board. Over.
- `demo-02_t01` **MRCC officer:** Ocean Pearl, this is MRCC Mumbai. Received mayday. I read your position one eight degrees five four minutes north, zero seven two degrees one two minutes east. Confirm, and is anyone injured? Over.
- `demo-02_t02` **Caller:** Affirmative. Two crew have burns. The fire is spreading to the accommodation. We are preparing the lifeboats. Over.

## demo-03: Matsya Devi (engine failure)

- `demo-03_t00` **Caller:** Pan pan, pan pan, pan pan. This is fishing boat Matsya Devi, Matsya Devi. Our engine has failed, we are drifting. Position zero nine degrees four five minutes north, zero seven five degrees five zero minutes east. Six persons on board, no injuries. Over.
- `demo-03_t01` **MRCC officer:** Matsya Devi, this is MRSC Kochi. Received pan pan. I read your position zero nine degrees four five minutes north, zero seven five degrees five zero minutes east. Confirm, over.
- `demo-03_t02` **Caller:** Correct. Water is too deep to anchor. We need a tow. Over.

## demo-04: Blue Heron (man overboard)

- `demo-04_t00` **Caller:** Mayday, mayday, mayday! This is sailing vessel Blue Heron, Blue Heron. Man overboard, man overboard! Position one five degrees two zero minutes north, zero seven three degrees two five minutes east. Four persons on board, one in the water. Over!
- `demo-04_t01` **MRCC officer:** Blue Heron, this is MRCC Mumbai. I read your position one five degrees two zero minutes north, zero seven three degrees two five minutes east. Confirm. Keep the person in sight and throw a life ring. Over.
- `demo-04_t02` **Caller:** Affirmative. Life ring is in the water, we can still see him. Please hurry. Over.

## demo-05: Jal Lakshmi (medical)

- `demo-05_t00` **Caller:** Pan pan, pan pan, pan pan. This is trawler Jal Lakshmi, Jal Lakshmi. One crew member has a serious medical emergency, chest pain, he is sweating. Position one seven degrees three zero minutes north, zero eight three degrees four five minutes east. Nine persons on board. Request medical evacuation. Over.
- `demo-05_t01` **MRCC officer:** Jal Lakshmi, this is MRSC Visakhapatnam. I read your position one seven degrees three zero minutes north, zero eight three degrees four five minutes east. Confirm. Is the patient conscious? Over.
- `demo-05_t02` **Caller:** Affirmative. He is conscious, but pain is getting worse. Over.

## demo-06: Coral Star (collision, capsizing)

- `demo-06_t00` **Caller:** Mayday, mayday, mayday. This is cargo ship Coral Star, Coral Star. We have collided with fishing boat Annapurna. The fishing boat is sinking. Position one one degrees zero zero minutes north, zero eight zero degrees zero five minutes east. We have eighteen persons on board. The fishing boat has seven crew in the water. Over.
- `demo-06_t01` **MRCC officer:** Coral Star, this is MRCC Chennai. I read your position one one degrees zero zero minutes north, zero eight zero degrees zero five minutes east. Confirm. Remain on scene and launch your rescue boat. Over.
- `demo-06_t02` **Caller:** Affirmative. Launching rescue boat now. We can see four men in the water. Over.
