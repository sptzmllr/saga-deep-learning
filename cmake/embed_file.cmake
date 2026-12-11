# Usage: cmake -DINPUT=<file> -DOUTPUT=<header> -DNAME=<symbol> -P embed_file.cmake
if(INPUT MATCHES "\\.json$")                                     # JSON schon beim Bauen pruefen
	file(READ "${INPUT}" TEXT)
	string(JSON TYPE ERROR_VARIABLE JSON_ERROR TYPE "${TEXT}")
	if(JSON_ERROR)
		message(FATAL_ERROR "${INPUT}: invalid JSON: ${JSON_ERROR}")
	endif()
endif()
file(READ "${INPUT}" HEX HEX)                                      # Datei als Hex-String: "23205350..."
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BYTES "${HEX}")  # -> "0x23,0x20,0x53,0x50,..."
string(REPEAT "0x..," 16 LINE)                                     # CMake-Regex kennt kein {16}
string(REGEX REPLACE "(${LINE})" "\\1\n\t" BYTES "${BYTES}")       # alle 16 Bytes ein Zeilenumbruch
get_filename_component(SRC "${INPUT}" NAME)
file(WRITE "${OUTPUT}.tmp"
"// generated from ${SRC} - do not edit\n#pragma once\n\n"
"static const unsigned char ${NAME}_Bytes[] = {\n\t${BYTES}0x00\n};\n\n"
"static const char *const ${NAME} = reinterpret_cast<const char *>(${NAME}_Bytes);\n")
file(COPY_FILE "${OUTPUT}.tmp" "${OUTPUT}" ONLY_IF_DIFFERENT)        # unveraenderter Inhalt -> kein Rebuild
file(REMOVE "${OUTPUT}.tmp")

