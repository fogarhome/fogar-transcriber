#include <gtest/gtest.h>
#include "utils/HallucinationGuard.h"

namespace { constexpr size_t kRate = 16000; }

TEST(HallucinationGuard, NormalTextIsNotHallucination) {
    EXPECT_FALSE(isHallucination("Hola, buenos días. ¿Cómo estás?", 5 * kRate));
}

TEST(HallucinationGuard, EmptyStringIsNotHallucination) {
    EXPECT_FALSE(isHallucination("", 5 * kRate));
}

TEST(HallucinationGuard, SingleWordIsNotHallucination) {
    EXPECT_FALSE(isHallucination("hola", 5 * kRate));
}

TEST(HallucinationGuard, TextOver500CharsIsHallucination) {
    std::string long_text(501, 'a');
    EXPECT_TRUE(isHallucination(long_text, 5 * kRate));
}

TEST(HallucinationGuard, Exactly500CharsIsNotHallucination) {
    // Boundary: 500 chars of distinct content must not trip the length guard
    // (uses single chars separated by spaces to avoid bigram/consecutive guards)
    std::string text;
    // Build a text with just short unique words up to ~500 chars
    for (int i = 0; text.size() < 498; ++i) {
        text += std::to_string(i) + " ";
    }
    text.resize(500);
    EXPECT_FALSE(isHallucination(text, 5 * kRate));
}

TEST(HallucinationGuard, FourConsecutiveIdenticalWordsIsHallucination) {
    EXPECT_TRUE(isHallucination("hola hola hola hola", 5 * kRate));
}

TEST(HallucinationGuard, ThreeConsecutiveIdenticalWordsIsNotHallucination) {
    EXPECT_FALSE(isHallucination("hola hola hola mundo", 5 * kRate));
}

TEST(HallucinationGuard, FourRepeatedBigramsIsHallucination) {
    // "la verdad" appears 4 times as a bigram
    EXPECT_TRUE(isHallucination("la verdad la verdad la verdad la verdad", 5 * kRate));
}

TEST(HallucinationGuard, ThreeRepeatedBigramsIsNotHallucination) {
    EXPECT_FALSE(isHallucination("la verdad la verdad la verdad", 5 * kRate));
}

TEST(HallucinationGuard, NormalLongSentenceIsNotHallucination) {
    EXPECT_FALSE(isHallucination(
        "El motor de transcripción procesa el audio en tiempo real "
        "usando una ventana deslizante con commit semántico basado "
        "en los timestamps de los segmentos de Whisper.", 15 * kRate));
}

// 20 s of fast Spanish: the old fixed limit of 500 bytes dropped the whole chunk.
TEST(HallucinationGuard, TwentySecondsOfFastSpeechIsNotHallucination) {
    const std::string text =
        "Bueno pues hoy he estado toda la mañana con lo de la casa y resulta que la caldera no funciona y he "
        "llamado al técnico y me ha dicho que hasta el jueves no puede venir y claro yo le he dicho que eso es "
        "mucho tiempo porque hace un frío tremendo y entonces me ha contestado que a lo mejor puede mandar a un "
        "compañero mañana por la tarde pero que no me lo asegura y mientras tanto he sacado el radiador pequeño "
        "del trastero y lo he puesto en el salón y parece que con eso vamos tirando aunque la factura de la luz "
        "va a ser terrible";
    ASSERT_GT(text.size(), 500u);
    EXPECT_FALSE(isHallucination(text, 20 * kRate));
    EXPECT_FALSE(isHallucination(text, 14 * kRate));   // 40 bytes per second
    EXPECT_TRUE(isHallucination(text, 13 * kRate));
}

TEST(HallucinationGuard, APhraseThatComesBackIsNotHallucination) {
    EXPECT_FALSE(isHallucination("lo que quiero es lo que te dije y lo que falta es lo que vimos ayer", 5 * kRate));
}

TEST(HallucinationGuard, ALongPhraseInALoopIsHallucination) {
    const std::string loop = "gracias por ver el vídeo ";
    EXPECT_FALSE(isHallucination("hola " + loop + loop + loop, 20 * kRate));
    EXPECT_TRUE(isHallucination("hola " + loop + loop + loop + loop, 20 * kRate));
}

TEST(HallucinationGuard, ALoopIsSeenThroughItsPunctuationAndCase) {
    EXPECT_TRUE(isHallucination("Gracias por ver, gracias por ver, gracias por ver, gracias por ver.", 20 * kRate));
    EXPECT_FALSE(isHallucination("no, no, no, no.", 20 * kRate));
}
