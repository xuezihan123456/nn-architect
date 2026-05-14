import { pytorchParser } from "./pytorch";

export type {
  ParseMetadata,
  ParseResult,
  ParseWarning,
  Parser,
  UnsupportedNode,
} from "./types";

export { ParseError } from "./types";
export { pytorchParser } from "./pytorch";

export const parsers = {
  pytorch: pytorchParser,
};
