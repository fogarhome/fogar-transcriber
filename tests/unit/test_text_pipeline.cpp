#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "text/TextPipeline.h"

// Every case of the E2 prototype bench (cases, holdout, holdout2), with the exact output
// expected from cleanText and the vocabulary each file used. Kinds: sc = self-correction that
// must resolve, amb = ambiguous (kept as is), trap = looks like a rule (kept as is),
// fmt = formatting rule.

using text::cleanText;
using text::TextEdit;
using text::TextInput;
using text::TextOutput;

namespace {

struct Case {
    std::string kind, raw, expected;
};
struct KnownMiss {
    std::string raw, wanted;
};

const std::vector<std::string> kMainVocab = {
    "Docker", "Kubernetes", "Postgres", "Redis", "large", "turbo"};
const std::vector<Case> kMainCases = {
    {"sc", "Prepara un plan para migrar la base de datos el martes, no, mejor el jueves por la tarde.", "Prepara un plan para migrar la base de datos el jueves por la tarde."},
    {"sc", "Quedamos el lunes, no, no, el miércoles.", "Quedamos el miércoles."},
    {"sc", "Saca los usuarios que no han entrado en 30 días, no, espera, en 90 días.", "Saca los usuarios que no han entrado en 90 días."},
    {"sc", "Pon el umbral en 0,5, no, perdona, 0,6.", "Pon el umbral en 0,6."},
    {"sc", "Llámame a las cinco, perdón, a las seis.", "Llámame a las 6."},
    {"sc", "El despliegue es el viernes, digo, el sábado.", "El despliegue es el sábado."},
    {"sc", "Reserva la sala para el 12, mejor dicho, para el 14.", "Reserva la sala para el 14."},
    {"sc", "Usa el modelo turbo, no, mejor large.", "Usa el modelo large."},
    {"sc", "La reunión es en marzo, quiero decir, en abril.", "La reunión es en abril."},
    {"sc", "Sube el límite a 20 MB, no, espera, a 50 MB.", "Sube el límite a 50 MB."},
    {"sc", "Haz que devuelva una lista, no, mejor una tupla.", "Haz que devuelva una tupla."},
    {"sc", "Arranca tres réplicas, no, no, cinco réplicas.", "Arranca cinco réplicas."},
    {"sc", "Despliega en Docker, no, mejor en Kubernetes.", "Despliega en Kubernetes."},
    {"sc", "Guárdalo en Redis, perdona, en Postgres.", "Guárdalo en Postgres."},
    {"sc", "Avísame mañana, no, mejor hoy.", "Avísame hoy."},
    {"sc", "Ponle un timeout de 10 segundos, no, espera, 30.", "Ponle un timeout de 30 segundos."},
    {"sc", "Son 200 usuarios, digo, 300 usuarios.", "Son 300 usuarios."},
    {"sc", "El sprint acaba el jueves, o sea, el viernes.", "El sprint acaba el viernes."},
    {"sc", "Repite la prueba cinco veces, no, mejor diez veces.", "Repite la prueba 10 veces."},
    {"sc", "Sale en la versión 5.1, no, perdona, en la 5.2.", "Sale en la versión 5.2."},
    {"sc", "Empieza el lunes, corrijo, el martes.", "Empieza el martes."},
    {"sc", "Pon beam 1, no, no, beam 5.", "Pon beam 5."},
    {"sc", "Llega en junio, bueno, mejor en julio.", "Llega en julio."},
    {"sc", "Compra dos licencias, perdón, cuatro licencias.", "Compra cuatro licencias."},
    {"sc", "Haz el backup el domingo, no, espera, el sábado, que el domingo no hay nadie.", "Haz el backup el sábado, que el domingo no hay nadie."},
    {"sc", "La latencia objetivo son 500 ms, no, mejor 700 ms.", "La latencia objetivo son 700 ms."},
    {"sc", "Escríbelo en un fichero, no, mejor en una nota.", "Escríbelo en una nota."},
    {"sc", "Mira los logs de ayer, no, no, de hoy.", "Mira los logs de hoy."},
    {"sc", "Ponle un 8, digo, un 9.", "Ponle un 9."},
    {"sc", "Prueba con el modelo large, perdón, con el turbo.", "Prueba con el modelo turbo."},
    {"sc", "Divide el texto en 3 párrafos, no, mejor en 4 párrafos.", "Divide el texto en 4 párrafos."},
    {"sc", "Revisa el PR de ayer, no, mejor el de hoy.", "Revisa el PR de hoy."},
    {"sc", "Mira el log del lunes, no, mejor el del martes.", "Mira el log del martes."},
    {"sc", "Usa la rama de ayer, no, perdona, la de hoy.", "Usa la rama de hoy."},
    {"sc", "Coge el fichero de marzo, digo, el de abril.", "Coge el fichero de abril."},
    {"sc", "Abre la issue de las cinco, no, mejor la de las seis.", "Abre la issue de las 6."},
    {"sc", "Pon el aviso para el lunes, no, mejor para el martes.", "Pon el aviso para el martes."},
    {"amb", "Pon uno, no dos, en la lista.", "Pon uno, no dos, en la lista."},
    {"amb", "Quiero el martes, no el jueves.", "Quiero el martes, no el jueves."},
    {"amb", "Devuelve una lista, no un diccionario.", "Devuelve una lista, no un diccionario."},
    {"amb", "Usa Postgres, no Redis, para las sesiones.", "Usa Postgres, no Redis, para las sesiones."},
    {"amb", "Son 30 días, no 90.", "Son 30 días, no 90."},
    {"trap", "No, no quiero que lo toques.", "No, no quiero que lo toques."},
    {"trap", "El lunes no puedo, el martes sí.", "El lunes no puedo, el martes sí."},
    {"trap", "El lunes no, el martes tampoco.", "El lunes no, el martes tampoco."},
    {"trap", "Es mejor el jueves que el martes.", "Es mejor el jueves que el martes."},
    {"trap", "El jueves mejor que el martes.", "El jueves mejor que el martes."},
    {"trap", "A las cinco o a las seis, como prefieras.", "A las 5 o a las 6, como prefieras."},
    {"trap", "El martes, perdona que insista, es festivo.", "El martes, perdona que insista, es festivo."},
    {"trap", "La 5.1.2 no tiene el arreglo, la 5.1.3 sí.", "La 5.1.2 no tiene el arreglo, la 5.1.3 sí."},
    {"trap", "En 30 días, no antes.", "En 30 días, no antes."},
    {"trap", "Desde mi punto de vista, está bien.", "Desde mi punto de vista, está bien."},
    {"trap", "Primero de todo, gracias por la ayuda.", "Primero de todo, gracias por la ayuda."},
    {"trap", "Compra uno, dos o tres paquetes.", "Compra uno, dos o tres paquetes."},
    {"trap", "Este fichero tiene un error.", "Este fichero tiene un error."},
    {"trap", "Uno de los problemas es la memoria.", "Uno de los problemas es la memoria."},
    {"trap", "Añade una nueva línea al final del fichero.", "Añade una nueva línea al final del fichero."},
    {"trap", "Estoy a punto de terminar.", "Estoy a punto de terminar."},
    {"trap", "Dos o tres días bastan.", "Dos o tres días bastan."},
    {"trap", "Digo yo que funcionará.", "Digo yo que funcionará."},
    {"trap", "Mejor dicho que hecho.", "Mejor dicho que hecho."},
    {"trap", "Espera a que termine el build.", "Espera a que termine el build."},
    {"trap", "No es el martes, es el jueves.", "No es el martes, es el jueves."},
    {"trap", "O sea, que el jueves no viene nadie.", "O sea, que el jueves no viene nadie."},
    {"fmt", "Quiero que hagas tres cosas: primero, lee el fichero server punto cpp, segundo, busca dónde se crea el hilo del watchdog y tercero, dime si se hace join en todos los caminos.", "Quiero que hagas tres cosas:\n1. Lee el fichero server.cpp\n2. Busca dónde se crea el hilo del watchdog\n3. Dime si se hace join en todos los caminos."},
    {"fmt", "Los pasos son uno, parar el contenedor de producción, dos, lanzar el banco con turbo, tres, volver a levantar producción.", "Los pasos son:\n1. Parar el contenedor de producción\n2. Lanzar el banco con turbo\n3. Volver a levantar producción."},
    {"fmt", "Lo primero es medir la VRAM libre, lo segundo cargar el modelo pequeño y lo tercero repetir con el grande.", "1. Medir la VRAM libre\n2. Cargar el modelo pequeño\n3. Repetir con el grande."},
    {"fmt", "La release cinco punto uno punto dos ya está desplegada.", "La release 5.1.2 ya está desplegada."},
    {"fmt", "Cambia CUDA doce punto dos por doce punto nueve punto uno.", "Cambia CUDA 12.2 por 12.9.1."},
    {"fmt", "Pon el umbral en cero coma seis.", "Pon el umbral en 0,6."},
    {"fmt", "Edita el fichero docker compose punto yml y el punto env.", "Edita el fichero docker compose.yml y el punto env."},
    {"fmt", "Espera treinta segundos y reintenta.", "Espera 30 segundos y reintenta."},
    {"fmt", "Abre el puerto ocho mil tres.", "Abre el puerto 8003."},
    {"fmt", "Eh, revisa el log, em, de ayer.", "revisa el log, de ayer."},
    {"fmt", "Termina el párrafo. Nueva línea. Ahora la conclusión.", "Termina el párrafo.\nAhora la conclusión."},
    {"fmt", "Lee config punto json y main punto py.", "Lee config.json y main.py."},
};

const std::vector<std::string> kHoldoutVocab = {
    "Docker", "Kubernetes", "Postgres", "Qwen", "Redis", "Whisper", "large", "turbo"};
const std::vector<Case> kHoldoutCases = {
    {"sc", "Envíalo el miércoles, no, mejor el martes.", "Envíalo el martes."},
    {"sc", "Necesito 4 GB, no, no, 8 GB.", "Necesito 8 GB."},
    {"sc", "Ponlo a las ocho, perdona, a las nueve.", "Ponlo a las 9."},
    {"sc", "Cámbialo a Qwen, no, mejor a Whisper.", "Cámbialo a Whisper."},
    {"sc", "Haz la demo en mayo, digo, en junio.", "Haz la demo en junio."},
    {"sc", "Lanza 2 workers, no, espera, 6 workers.", "Lanza 6 workers."},
    {"sc", "El límite son 100 tokens, quiero decir, 150 tokens.", "El límite son 150 tokens."},
    {"sc", "Guárdalo en una tabla, no, mejor en un fichero.", "Guárdalo en un fichero."},
    {"sc", "Sube a la 3.2, perdón, a la 3.3.", "Sube a la 3.3."},
    {"sc", "Revisa el PR de ayer, no, mejor el de hoy.", "Revisa el PR de hoy."},
    {"sc", "Espera 5 minutos, o sea, 10 minutos.", "Espera 10 minutos."},
    {"sc", "Prueba con Redis, bueno, no, mejor con Postgres.", "Prueba con Postgres."},
    {"amb", "Usa el lunes, no el martes, para el despliegue.", "Usa el lunes, no el martes, para el despliegue."},
    {"amb", "Quiero 8 GB, no 4.", "Quiero 8 GB, no 4."},
    {"trap", "No, no lo hagas todavía.", "No, no lo hagas todavía."},
    {"trap", "Mañana no, pasado mañana tampoco.", "Mañana no, pasado mañana tampoco."},
    {"trap", "Perdona, ¿me repites el comando?", "Perdona, ¿me repites el comando?"},
    {"trap", "El viernes no hay despliegues, el lunes sí.", "El viernes no hay despliegues, el lunes sí."},
    {"trap", "Digo lo que pienso.", "Digo lo que pienso."},
    {"trap", "Es mejor Postgres que Redis para esto.", "Es mejor Postgres que Redis para esto."},
    {"trap", "Mejor el martes que nunca.", "Mejor el martes que nunca."},
    {"trap", "Espera, que lo miro.", "Espera, que lo miro."},
};

const std::vector<std::string> kHoldout2Vocab = {
    "Docker", "Kubernetes", "Ollama", "Postgres", "Qwen", "Redis", "Whisper", "large", "turbo"};
const std::vector<Case> kHoldout2Cases = {
    {"sc", "Revisa los commits de ayer, no, mejor los de hoy.", "Revisa los commits de hoy."},
    {"sc", "Mándalo el jueves, perdona, el viernes por la mañana.", "Mándalo el viernes por la mañana."},
    {"sc", "Cárgalo con Ollama, no, mejor con Docker.", "Cárgalo con Docker."},
    {"sc", "Ponlo en la versión 2.4, digo, en la 2.5.", "Ponlo en la versión 2.5."},
    {"sc", "Usa una cola, no, espera, una pila.", "Usa una pila."},
    {"sc", "La factura de enero, no, mejor la de febrero.", "La factura de febrero."},
    {"sc", "Mide la latencia 3 veces, quiero decir, 5 veces.", "Mide la latencia 5 veces."},
    {"sc", "Avisa a las diez, corrijo, a las once.", "Avisa a las 11."},
    {"sc", "Crea un índice, no, mejor una vista.", "Crea una vista."},
    {"sc", "El corte es en 12 segundos, o sea, en 20 segundos.", "El corte es en 20 segundos."},
    {"sc", "Llévalo al lunes, no, no, al martes, que el lunes es festivo.", "Llévalo al martes, que el lunes es festivo."},
    {"amb", "Prefiero Redis, no Postgres.", "Prefiero Redis, no Postgres."},
    {"amb", "Ponle 3 reintentos, no 5.", "Ponle 3 reintentos, no 5."},
    {"trap", "El martes no trabajo, el miércoles sí.", "El martes no trabajo, el miércoles sí."},
    {"trap", "No, mejor no lo toques.", "No, mejor no lo toques."},
    {"trap", "Perdona el retraso, ya lo tengo.", "Perdona el retraso, ya lo tengo."},
    {"trap", "Mejor Docker que Kubernetes para esto.", "Mejor Docker que Kubernetes para esto."},
    {"trap", "Digo que el jueves es tarde.", "Digo que el jueves es tarde."},
    {"trap", "O sea, el lunes no vienes.", "O sea, el lunes no vienes."},
    {"trap", "Espera, el martes, no sé si puedo.", "Espera, el martes, no sé si puedo."},
    {"trap", "En marzo no, en abril tampoco.", "En marzo no, en abril tampoco."},
};

// Known limitations (verb repairs, 'no, no, N unit' after a unit, a second clause): the rules do not
// repair these, so the input must come back unchanged. `wanted` is what the prototype hoped for.
const std::vector<KnownMiss> kKnownMisses = {
    {"Borra, no, mejor archiva el fichero viejo.", "Archiva el fichero viejo."},
    {"Entrega el viernes, no, no, el lunes que viene.", "Entrega el lunes que viene."},
    {"Cancela la reunión, no, mejor muévela al jueves.", "Muévela al jueves."},
    {"Deja 15 minutos de margen, no, no, 20 minutos.", "Deja 20 minutos de margen."},
};

TextOutput run(const std::string& raw, const std::vector<std::string>& vocab = {}) {
    TextInput in;
    in.raw = raw;
    in.vocabulary = vocab;
    return cleanText(in);
}

bool hasKind(const TextOutput& o, const std::string& kind) {
    return std::any_of(o.edits.begin(), o.edits.end(), [&](const TextEdit& e) { return e.kind == kind; });
}

void checkTable(const std::vector<Case>& cases, const std::vector<std::string>& vocab) {
    for (const auto& c : cases) {
        const TextOutput out = run(c.raw, vocab);
        EXPECT_EQ(out.text, c.expected) << "[" << c.kind << "] " << c.raw;
        EXPECT_EQ(out.raw, c.raw);
        if (c.kind == "amb" || c.kind == "trap") {
            EXPECT_FALSE(hasKind(out, "self_correction")) << "[" << c.kind << "] " << c.raw;
            if (c.expected == c.raw) EXPECT_TRUE(out.edits.empty()) << "[" << c.kind << "] " << c.raw;
        }
        if (out.text != c.raw) EXPECT_FALSE(out.edits.empty()) << c.raw;   // a change is always reported
    }
}

}  // namespace

TEST(TextPipeline, PrototypeCases) { checkTable(kMainCases, kMainVocab); }
TEST(TextPipeline, PrototypeHoldout) { checkTable(kHoldoutCases, kHoldoutVocab); }
TEST(TextPipeline, PrototypeHoldout2) { checkTable(kHoldout2Cases, kHoldout2Vocab); }

TEST(TextPipeline, KnownLimitationsStayUnchanged) {
    for (const auto& m : kKnownMisses) {
        const TextOutput out = run(m.raw, kHoldout2Vocab);
        EXPECT_EQ(out.text, m.raw);
        EXPECT_TRUE(out.edits.empty()) << m.raw;
        EXPECT_NE(out.text, m.wanted);
    }
}

TEST(TextPipeline, LiteralModeReturnsRawUnchanged) {
    TextInput in;
    in.raw = "Eh,  el lunes, no, mejor el martes, cinco punto uno. Nueva línea. Hola";
    in.mode = "literal";
    const TextOutput out = cleanText(in);
    EXPECT_EQ(out.text, in.raw);
    EXPECT_EQ(out.raw, in.raw);
    EXPECT_TRUE(out.edits.empty());
    in.mode = "clean";
    EXPECT_NE(cleanText(in).text, in.raw);
    in.mode = "";   // anything but "literal" cleans; the protocol layer validates the value
    EXPECT_NE(cleanText(in).text, in.raw);
}

TEST(TextPipeline, DefaultModeIsClean) {
    TextInput in;
    in.raw = "Quedamos el lunes, no, no, el miércoles.";
    EXPECT_EQ(in.mode, "clean");
    EXPECT_EQ(cleanText(in).text, "Quedamos el miércoles.");
}

TEST(TextPipeline, VocabularyDecidesWhetherTwoTermsAreTheSameKind) {
    const std::string raw = "Usa el modelo turbo, no, mejor large.";
    EXPECT_EQ(run(raw).text, raw);                                       // unknown words: left alone
    EXPECT_EQ(run(raw, {"Turbo", "LARGE"}).text, "Usa el modelo large.");   // case-insensitive
    EXPECT_EQ(run("Pásalo a Qwén, no, mejor a Whisper.", {"qwen", "whisper"}).text, "Pásalo a Whisper.");   // accents folded
}

TEST(TextPipeline, EditsListKindsAndText) {
    {
        const TextOutput o = run("Pon el umbral en 0,5, no, perdona, 0,6.");
        ASSERT_EQ(o.edits.size(), 1u);
        EXPECT_EQ(o.edits[0].kind, "self_correction");
        EXPECT_EQ(o.edits[0].from, "0,5, no, perdona,");
        EXPECT_EQ(o.edits[0].to, "0,6.");
    }
    {
        const TextOutput o = run("Eh, revisa el log, em, de ayer.");
        ASSERT_EQ(o.edits.size(), 2u);
        EXPECT_EQ(o.edits[0].kind, "filler");
        EXPECT_EQ(o.edits[0].from, "Eh,");
        EXPECT_EQ(o.edits[0].to, "");
        EXPECT_EQ(o.edits[1].kind, "filler");
    }
    {
        const TextOutput o = run("Abre el puerto ocho mil tres.");
        ASSERT_EQ(o.edits.size(), 1u);
        EXPECT_EQ(o.edits[0].kind, "number");
        EXPECT_EQ(o.edits[0].from, "ocho mil tres.");
        EXPECT_EQ(o.edits[0].to, "8003.");
    }
    {
        const TextOutput o = run("La release cinco punto uno punto dos ya está desplegada.");
        ASSERT_EQ(o.edits.size(), 1u);
        EXPECT_EQ(o.edits[0].kind, "version");
        EXPECT_EQ(o.edits[0].to, "5.1.2");
    }
    {
        const TextOutput o = run("Lee config punto json y main punto py.");
        ASSERT_EQ(o.edits.size(), 2u);
        EXPECT_EQ(o.edits[0].kind, "file");
        EXPECT_EQ(o.edits[0].to, "config.json");
        EXPECT_EQ(o.edits[1].kind, "file");
        EXPECT_EQ(o.edits[1].to, "main.py.");
    }
    {
        const TextOutput o = run("Termina el párrafo. Nueva línea. Ahora la conclusión.");
        ASSERT_EQ(o.edits.size(), 1u);
        EXPECT_EQ(o.edits[0].kind, "punctuation");
        EXPECT_EQ(o.edits[0].to, "\n");
    }
    {
        const TextOutput o = run("Lo primero es medir la VRAM libre, lo segundo cargar el modelo pequeño y lo tercero repetir con el grande.");
        ASSERT_EQ(o.edits.size(), 1u);
        EXPECT_EQ(o.edits[0].kind, "list");
        EXPECT_EQ(o.edits[0].to, o.text);
    }
    EXPECT_TRUE(run("Este fichero tiene un error.").edits.empty());
}

TEST(TextPipeline, DictatedParagraphBreaks) {
    EXPECT_EQ(run("Fin del bloque. Nuevo párrafo. Empieza otro.").text, "Fin del bloque.\n\nEmpieza otro.");
    EXPECT_EQ(run("Nueva línea. Hola.").text, "Hola.");
    EXPECT_EQ(run("Cierra el bloque. Punto y aparte.").text, "Cierra el bloque.");
    EXPECT_EQ(run("Añade nueva línea, luego sigue.").text, "Añade nueva línea, luego sigue.");   // not a standalone clause
}

TEST(TextPipeline, EmptyAndOddInputNeverCrash) {
    EXPECT_EQ(run("").text, "");
    EXPECT_EQ(run("   \t\n ").text, "");
    EXPECT_EQ(run(",").text, ",");
    EXPECT_EQ(run("no, no,").text, "no, no,");
    EXPECT_FALSE(run("mil mil mil mil mil mil mil mil mil mil mil mil").text.empty());
    EXPECT_FALSE(run("dos mil mil mil mil mil mil mil mil mil mil mil mil mil mil días").text.empty());   // no overflow
    // truncated and malformed UTF-8 must not read out of bounds
    run("El lunes, no, mejor el \xC3");
    run("\xE2\x80");
    run("a" "\xFF" "\xFE" ", no, mejor " "\xC2");
    run("\xC3\xA1\xC3 punto py");
    run("uno\xE2\x80\xA6 punto dos\xC2");
    run("primero \xC2\xBF, segundo \xC2\xA1");
}

TEST(TextPipeline, ThreeHundredWordsTakeUnderFiveMilliseconds) {
    std::string raw;
    size_t words = 0;
    auto add = [&](const std::string& s) {
        raw += (raw.empty() ? "" : " ") + s;
        words += static_cast<size_t>(std::count(s.begin(), s.end(), ' ')) + 1;
    };
    while (words < 300) {
        for (const auto* c : {&kMainCases, &kHoldoutCases, &kHoldout2Cases})
            for (const auto& k : *c)
                if (words < 300) add(k.raw);
    }
    TextOutput warm = run(raw, kMainVocab);
    EXPECT_FALSE(warm.text.empty());
    double best = 1e9;
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        const TextOutput o = run(raw, kMainVocab);
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        EXPECT_FALSE(o.text.empty());
    }
    EXPECT_LT(best, 5.0) << "300 words took " << best << " ms";
}

TEST(TextPipeline, ModuleDoesNoLogging) {
    std::ifstream f(std::string(PROJECT_ROOT) + "/src/text/TextPipeline.h");
    ASSERT_TRUE(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    for (const char* banned : {"cout", "cerr", "clog", "printf", "puts(", "spdlog", "LOG_", "whisper_log", "syslog"})
        EXPECT_EQ(src.find(banned), std::string::npos) << banned;
}
